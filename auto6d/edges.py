"""One common rigid update from calibrated RGB silhouette observations.

Distances in the reference camera are metres. The only z-buffer used here is
rendered from the current pose. Mask support gates correspondence search;
displacements come from colour transitions, never from a target pose.
"""

from __future__ import annotations
import torch
from torch.nn import functional as F


def _rim(z, size=1024):
    """Area-stratified sampling of foreground/background *interfaces*."""
    v, h, w = z.shape
    sil = z > 0
    ring = torch.stack(
        [sil & ~sil.roll(sign, axis) for axis in (2, 1) for sign in (-1, 1)], 1
    )
    ring[:, :, :3] = ring[:, :, -3:] = False
    ring[:, :, :, :3] = ring[:, :, :, -3:] = False
    cumulative = ring.flatten(1).cumsum(1, dtype=torch.int32)
    count = cumulative[:, -1:]
    limits = count.clamp(max=size)
    j = torch.arange(size, device=z.device)[None]
    sample = ((2 * j + 1) * count // (2 * limits.clamp_min(1))).int() + 1
    where = torch.searchsorted(cumulative, sample).clamp_max(4 * h * w - 1)
    index = where % (h * w)
    xy = torch.stack((index % w, index // w), -1).float()
    axis = xy.new_tensor([[1, 0], [-1, 0], [0, 1], [0, -1]])[where // (h * w)]
    # Smooth normals along the rim so raster staircases do not invent two
    # independent constraints at a single diagonal edge.
    sm = F.avg_pool2d(sil[:, None].float(), 5, 1, 2)[:, 0]
    grad = torch.stack([sm.roll(1, k) - sm.roll(-1, k) for k in (2, 1)], -1)
    grad = grad.flatten(1, 2).gather(1, index[..., None].expand(-1, -1, 2))
    unit = F.normalize(grad, dim=-1)
    dot = (unit * axis).sum(-1)
    return (
        xy + 0.5 * axis,
        unit,
        z.flatten(1).gather(1, index),
        (j < limits) & (dot > 0.28),
    )


def _increment(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(z)
    a = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(-1, 3, 3)
    theta = v.norm(dim=-1)[:, None, None] / torch.pi
    eye = torch.eye(3, device=v.device)
    return (
        eye + torch.sinc(theta) * a + 0.5 * torch.sinc(theta * 0.5).square() * (a @ a)
    )
