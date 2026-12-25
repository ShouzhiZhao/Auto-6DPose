"""Metric camera geometry and differentiable rigid alignment, using column poses."""

import torch
from torch.nn import functional as F


def random_rotation(n, device):
    """Haar-uniform SO(3) via Gram-Schmidt on two independent Gaussian vectors."""
    a, b = torch.randn(2, n, 3, device=device)
    x = F.normalize(a, dim=-1)
    z = F.normalize(torch.linalg.cross(x, b), dim=-1)
    return torch.stack((x, torch.linalg.cross(z, x), z), dim=-1)


def change_cad_frame(batch):
    Q = random_rotation(len(batch["points"]), batch["points"].device)
    return dict(
        batch, points=batch["points"] @ Q.mT, normals=batch["normals"] @ Q.mT, R=batch["R"] @ Q.mT
    )


def unproject(z, K):
    """B1HW depth (m), B33 pinhole K -> BHW3 camera XYZ (m), integer pixel centers."""
    h, w = z.shape[-2:]
    u = torch.arange(w, device=z.device)
    v = torch.arange(h, device=z.device)
    x = (u[None, None, :] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]
    y = (v[None, :, None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
    return torch.stack((x * z[:, 0], y * z[:, 0], z[:, 0]), dim=-1)


class _Procrustes(torch.autograd.Function):
    """SO(3) polar factor of H.T. Differentiate the stationary condition R H = (R H).T.

    This avoids the undefined individual SVD factor gradients for equal singular
    values. Clamp small sums of signed singular values at degenerate solutions.
    """

    @staticmethod
    def forward(ctx, H):
        u, s, vt = torch.linalg.svd(H)
        v = vt.mT
        # sign(det(V U^T)), computed directly to avoid LU synchronization
        a, b, c = (v @ u.mT).unbind(-1)
        sign = (torch.linalg.cross(a, b) * c).sum(-1).sign()
        v = torch.cat((v[:, :, :2], v[:, :, 2:] * sign[:, None, None]), dim=2)
        s = torch.cat((s[:, :2], s[:, 2:] * sign[:, None]), dim=1)
        ctx.save_for_backward(u, s, v)
        return v @ u.mT

    @staticmethod
    def backward(ctx, grad):
        u, s, v = ctx.saved_tensors
        b = v.mT @ grad @ u
        denom = (s[:, :, None] + s[:, None, :]).clamp_min(1e-5)
        return u @ ((b.mT - b) / denom) @ v.mT


def weighted_kabsch(p, q, weights, diameter):
    """Full soft weights B x M x N linking CAD p to camera q. Translation in metres."""
    with torch.autocast(device_type=p.device.type, enabled=False):
        w = weights.to(p.dtype)
        w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-16)
        p0 = (p * w.sum(2, keepdim=True)).sum(1, keepdim=True)
        q0 = (q * w.sum(1).unsqueeze(-1)).sum(1, keepdim=True)
        d = diameter[:, None, None]
        H = ((p - p0) / d).mT @ (w @ ((q - q0) / d))
        R = _Procrustes.apply(H)
        t = (q0 - p0 @ R.mT).squeeze(1)
        return R, t


def transform(p, R, t):
    return p @ R.mT + t[:, None]


def pose_errors(pred, batch):
    """Per-example sampled ADD/diameter, geodesic angle (deg), translation (mm)."""
    p = batch["points"]
    x = transform(p, pred["R"], pred["t"])
    y = transform(p, batch["R"], batch["t"])
    add = (x - y).norm(dim=-1).mean(-1) / batch["diameter"]
    cos = ((pred["R"] * batch["R"]).sum((1, 2)) - 1) * 0.5
    angle = cos.clamp(-1, 1).acos().rad2deg()
    trans = (pred["t"] - batch["t"]).norm(dim=-1) * 1000
    return add, angle, trans
