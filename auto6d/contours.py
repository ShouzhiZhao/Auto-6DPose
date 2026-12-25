"""Calibrated multi-camera silhouette alignment using intensity only.

Inputs and outputs are in reference-camera millimetres. All cameras constrain
a single rigid update. Geometry comes exclusively from the supplied CAD.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pose6d import v11f_render as render
from .edges import _rim, _increment

SIDE = 224


def bank_for(meshes, dev):
    bank = {}
    for oid, (m, info) in meshes.items():
        v = torch.tensor(np.asarray(m.vertices), device=dev, dtype=torch.float32)
        f = torch.tensor(np.asarray(m.faces), device=dev, dtype=torch.int32)
        bank[oid] = (v, f, 0.5 * (v.amin(0) + v.amax(0)), float(info["diameter"]))
    return bank


def _samples(gray, xy, n, valid):
    steps = xy.new_tensor(list(range(-9, 10)))
    q = xy[:, :, None] + steps[:, None] * n[:, :, None]
    grid = (q + 0.5) * (2 / SIDE) - 1
    line = F.grid_sample(gray, grid, align_corners=False)
    good = valid & (line[:, 1].amin(-1) > 0.99)
    trace = line[:, 0]
    contrast = (trace[..., 2:] - trace[..., :-2]).abs()
    shift = steps[1:-1]
    conf = contrast / (0.055 + contrast)
    inside = conf[..., 5:-5]
    center = (inside * torch.exp(-0.5 * (shift[5:-5] / 1.8) ** 2)).amax(-1)
    noise = 0.5 * (conf[..., :4].amax(-1) + conf[..., -4:].amax(-1))
    local = (center - 0.70 * noise).clamp(-0.25, 0.95) * good
    idx = valid.sum(-1).clamp_min(64)
    q = local.sum(-1) / idx
    features = (contrast - 0.018).clamp(0, 0.22) / (1 + (shift / 4.0).square())
    peak, at = features.max(-1, keepdim=True)
    near = (shift - shift[at]).abs() <= 1
    second = features.masked_fill(near, 0).amax(-1, keepdim=True)
    weights = contrast * near
    offset = (weights * shift).sum(-1) / weights.sum(-1).clamp_min(1e-7)
    w = ((peak - second)[..., 0] * good).clamp(0, 0.16)
    return q, offset, w, good.sum(-1)


def _solve(A, b, w, count, views):
    # IRLS in the reference frame. Keep the prior if the views do not
    # constrain the same motion. Normalize each view before stacking.
    A = A.reshape(count, views, -1, 6)
    w = w.reshape(count, views, -1)
    b = b.reshape(count, views, -1)
    w = w / w.sum(-1, keepdim=True).clamp_min(5)
    x = torch.zeros_like(A[:, 0, 0, :])
    eye = torch.eye(6, device=A.device)
    for radius in (3.0, 1.8, 1.1):
        residual = (A * x[:, None, None]).sum(-1) - b
        weight = w / (1 + (residual / radius).square())
        left = A.mT * weight[:, :, None, :]
        H = (left @ A).sum(1)
        g = (left @ b[..., None]).sum(1)
        H = (
            H
            + eye * (0.005 * H.diagonal(dim1=-2, dim2=-1).mean(1) + 1.0)[:, None, None]
        )
        u, code = torch.linalg.solve_ex(H, g)
        x = torch.where((code == 0)[:, None] & u[:, :, 0].isfinite(), u[:, :, 0], 0.0)
    scale = torch.maximum(x[:, :3].norm(dim=1) / 0.045, x[:, 3:].norm(dim=1) / 0.012)
    return x / scale.clamp_min(1.0)[:, None]


@torch.inference_mode()
def refine(views, rows, bank, dev):
    if not rows or len(views) < 2:
        return [dict(x, edge=0.0, gain=0.0, moved=False) for x in rows]
    N, V = len(rows), len(views)
    labels = [g["oid"] for g in rows]
    rot = torch.tensor([g["R"] for g in rows], device=dev, dtype=torch.float32).reshape(
        -1, 3, 3
    )
    trans = rot.new_tensor([g["t"] for g in rows])
    geom = torch.stack([bank[k][2] for k in labels])
    dia = rot.new_tensor([bank[k][3] for k in labels])
    center = trans + (rot @ geom[..., None]).squeeze(-1)
    Tv = rot.new_tensor(np.stack([v.view_to_ref for v in views]))
    Q = Tv[:, :3, :3]
    B = Tv[:, :3, 3]
    K = rot.new_tensor(np.stack([v.K for v in views]))
    local = (Q.mT[None] @ (center[:, None] - B)[..., None]).squeeze(-1)
    uv = (K[None] @ local[..., None]).squeeze(-1)
    projected = uv[..., :2] / uv[..., 2:].clamp_min(1)
    span = (1.36 * K[:, 0, 0] * dia[:, None] / local[:, :, 2].clamp_min(1)).clamp_min(
        18.0
    )
    kc = K[None].expand(N, -1, -1, -1).clone()
    kc[:, :, :2, :] *= (SIDE / span)[..., None, None]
    kc[:, :, :2, 2] += (SIDE - 1) * 0.5 - projected * (SIDE / span)[..., None]
    grid = torch.arange(SIDE, device=dev) - 0.5 * (SIDE - 1)
    offset = torch.stack(torch.meshgrid(grid, grid, indexing="xy"), -1) / SIDE
    patches = []
    for k, v in enumerate(views):
        h, w = v.rgb.shape[:2]
        native = projected[:, k, None, None, :] + offset * span[:, k, None, None, None]
        image = torch.as_tensor(v.rgb, device=dev).float().mean(-1) / 255.0
        grid = (native + 0.5) * rot.new_tensor([2 / w, 2 / h]) - 1
        lum = F.grid_sample(
            image[None, None], grid.reshape(1, N * SIDE, SIDE, 2), align_corners=False
        ).reshape(N, SIDE, SIDE)
        ok = (grid.abs().amax(-1) < 0.997) & (
            local[:, k, 2, None, None] > dia[:, None, None]
        )
        patches.append(torch.stack([lum, ok.float()], 1))
    gray = torch.stack(patches, 1).flatten(0, 1)
    inv = torch.linalg.inv(kc.flatten(0, 1))
    index = {
        o: [i for i, a in enumerate(labels) if a == o] for o in sorted(set(labels))
    }

    def linearize(R, C, solve):
        t = C - (R @ geom[..., None]).squeeze(-1)
        r = Q.mT[None] @ R[:, None]
        u = (Q.mT[None] @ (t[:, None] - B)[..., None]).squeeze(-1)
        z = rot.new_empty(N, V, SIDE, SIDE)
        for o, ids in index.items():
            v, f = bank[o][:2]
            xyz = render.project(
                v, r[ids].flatten(0, 1), u[ids].flatten(0, 1), kc[ids].flatten(0, 1)
            )
            z[ids] = render.raster(xyz, f, SIDE)[0].reshape(-1, V, SIDE, SIDE)
        xy, n, d, valid = _rim(z.flatten(0, 1), 512)
        score, delta, w, coverage = _samples(gray, xy, n, valid)
        score = score.reshape(N, V)
        if not solve:
            return score
        ray = torch.cat([xy, torch.ones_like(d[..., None])], -1) @ inv.mT
        q = Q[None].expand(N, -1, -1, -1).flatten(0, 1)
        xyz = (d[..., None] * ray) @ q.mT + B.repeat(N, 1)[:, None, :]
        length = dia.repeat_interleave(V)[:, None, None]
        rel = (xyz - C.repeat_interleave(V, 0)[:, None, :]) / length
        gradient = n @ kc.flatten(0, 1)[:, :2]
        gradient[..., 2] -= (gradient * ray).sum(-1)
        normal = (gradient @ q.mT) * (length / d[..., None].clamp_min(0.1))
        A = torch.cat([torch.linalg.cross(rel, normal), normal], -1)
        dx = _solve(A, delta, w, N, V)
        return score, coverage.reshape(N, V), dx

    old, coverage, dx = linearize(rot, center, True)
    R = _increment(dx[:, :3]) @ rot
    C = center + dia[:, None] * dx[:, 3:]
    _, _, second = linearize(R, C, True)
    R = _increment(second[:, :3]) @ R
    C = C + dia[:, None] * second[:, 3:]
    newer = linearize(R, C, False)
    enough = coverage >= 75
    den = enough.sum(1).clamp_min(1)
    mean = lambda a: (a * enough).sum(-1) / den
    gain = mean(newer - old)
    # A single strong contour may be a distractor. Require agreement
    # from a second camera and no material loss in the reference view.
    move = (
        (gain > 0.009)
        & (((newer > old + 0.003) & enough).sum(1) >= 2)
        & (newer[:, 0] >= old[:, 0] - 0.018)
        & (mean(newer) > 0.08)
        & ((C - center).norm(dim=1) < 0.018 * dia)
    )
    t = C - (R @ geom[..., None]).squeeze(-1)
    values = torch.cat(
        [R.flatten(1), t, mean(old)[:, None], gain[:, None], move[:, None]], -1
    ).tolist()
    return [
        dict(x, edge=z[12], gain=z[13], moved=bool(z[14]), R_new=z[:9], t_new=z[9:12])
        for x, z in zip(rows, values)
    ]
