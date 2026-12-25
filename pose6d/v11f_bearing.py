"""Robust calibrated perspective initialization in the tangent plane of a bundle.

A single pose per ray query, using the best-supported camera to fix metric scale.
A fixed-point weighted fit follows the scaled-orthographic initialization, with
the actual per-anchor projective depths updated on every pass. All cameras then
participate in the common rig solve. No pose / sensor depth labels are read.
"""

import torch
from torch.nn import functional as F


@torch.no_grad()
def perspective(g, X, obs):
    raw = obs["weight"]
    batch = torch.arange(len(raw), device=X.device)
    index = raw.sum(-1).argmax(-1)
    confidence = raw[batch, index].double()
    # Use a tangent camera looking along the weighted central bearing. This
    # keeps the camera principal point and an off-centre crop distinct.
    rays = obs["ray"][batch, index].double()
    center = F.normalize((confidence[..., None] * rays).sum(1), dim=-1)
    fallback = g["Q"][index, :, 2].double()
    center = torch.where((confidence.sum(-1) > 1.0e-9)[:, None], center, fallback)
    up = g["Q"][index, :, 1].double()
    right = F.normalize(torch.linalg.cross(up, center), dim=1)
    frame = torch.stack((right, torch.linalg.cross(center, right), center), dim=1)
    q = rays @ frame.mT
    p = q[..., :2] / q[..., 2:].clamp_min(0.1)
    focal = g["K"][index, 0, 0].double()
    shape = X.double() / g["d"].double()
    eye = torch.eye(3, device=X.device, dtype=torch.float64)
    weight = confidence
    offset = torch.zeros_like(weight)
    ok = (confidence > 0).sum(-1) >= 6
    for scale in (0.14, 0.08, 0.04, 0.022, 0.014, 0.010):
        w = weight / weight.sum(-1, keepdim=True).clamp_min(1.0e-15)
        xyz0 = w @ shape
        src = shape - xyz0[:, None]
        pixels = p * (1 + offset[..., None])
        mean = (w[..., None] * pixels).sum(1)
        tgt = pixels - mean[:, None]
        cov = (w[..., None] * src).mT @ src
        cross = (w[..., None] * tgt).mT @ src
        # Polar decomposition of the 2x3 fit preserves both translation
        # scale and the handedness of the two orientation rows.
        fit = torch.linalg.solve(cov + 1.0e-9 * eye, cross.mT).mT
        U, s, Vh = torch.linalg.svd(fit, full_matrices=False)
        rows = U @ Vh
        rot = torch.cat([rows, torch.linalg.cross(rows[:, 0], rows[:, 1])[:, None]], 1)
        invd = s.mean(-1).clamp_min(1.0e-7)
        anchor = src @ rot.mT
        tm = F.pad(mean, (0, 1), value=1.0) / invd[:, None]
        pos = tm - (xyz0[:, None] @ rot.mT)[:, 0]
        offset = anchor[..., 2] * invd[:, None]
        cam = anchor + tm[:, None]
        reproj = cam[..., :2] / cam[..., 2:].clamp_min(0.01)
        r = (reproj - p).square().sum(-1)
        # Cauchy reweighting in the actual image plane. A distant solution
        # cannot lower its cost simply by shrinking all metric residuals.
        tau = (scale * g["side"] / focal).clamp_min(1.5 / focal)
        weight = confidence / (1.0 + r / tau[:, None].square())
    extent = torch.linalg.eigvalsh(cov)
    ok = (
        ok
        & (extent[:, 0] > 1.0e-6 * extent[:, -1])
        & (extent[:, 1] > 1.0e-6)
        & (s[:, 1] > 0.1 * s[:, 0])
    )
    rotation = (frame.mT @ rot).float()
    t = g["b"][index] + g["d"] * (pos[:, None] @ frame)[:, 0].float()
    ok = ok & (t[:, 2] > 0.01) & torch.isfinite(t).all(1)
    return rotation, t, ok


def bearing_error(g, X, R, u, obs):
    """Robust reprojection cost for comparing relative- and full-perspective fits."""
    ref = X @ R.mT + u[:, None]
    cam = (ref[:, None] - g["b"][None, :, None]) @ g["Q"][None]
    pr = cam @ g["K"][None].mT
    pix = pr[..., :2] / pr[..., 2:].clamp_min(0.001)
    sq = ((pix - obs["uv"]) / (0.025 * g["side"])).square().sum(-1)
    w = obs["weight"]
    return ((torch.log1p(sq) + 10.0 * (cam[..., 2] < 0.01)) * w).sum((1, 2)) / w.sum(
        (1, 2)
    ).clamp_min(1.0e-9)
