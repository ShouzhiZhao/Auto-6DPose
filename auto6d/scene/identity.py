"""CAD silhouette descriptors and color statistics for identity checks."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from pose6d.rendering import project, raster


def directions(k, device):
    camera = []
    for i in range(k):
        z = (i + 0.5) / k * 2 - 1
        a = i * math.pi * (3 - math.sqrt(5))
        w = math.sqrt(1 - z * z)
        v = np.array([w * math.cos(a), w * math.sin(a), z])
        x = np.array([-math.sin(a), math.cos(a), 0])
        camera.append(np.stack([x, np.cross(v, x), v]))
    for a in np.eye(3):
        for sign in (1, -1):
            v = sign * a
            x = np.roll(a, 1)
            camera.append(np.stack([x, np.cross(v, x), v]))
    return torch.tensor(np.stack(camera), device=device, dtype=torch.float32)


def twist(k, device):
    return torch.tensor(
        Rotation.from_euler("z", np.arange(k)[:, None] * 2 * np.pi / k).as_matrix(),
        device=device,
        dtype=torch.float32,
    )


# Center and scale features to compare masks and observed depths under rotation.
# Descriptors are bilinear histograms of occupied pixels, height and curvature.
def descriptor(p, good, side=15):
    w = good.float()
    n = w.sum(1).clamp_min(1)
    mid = (w[..., None] * p).sum(1) / n[:, None]
    off = p - mid[:, None]
    std = ((off**2 * w[..., None]).sum(1) / n[:, None]).clamp_min(0.01).sqrt()
    scale = std[:, :2].norm(dim=-1).clamp_min(2.0)
    unit = off / scale[:, None, None]
    xy = (side - 1) * 0.5 + unit[:, :, :2] * (side * 0.23)
    base = xy.floor()
    delta = xy - base
    uv = base.long().clamp(0, side - 2)
    x, y = delta.unbind(-1)
    idx = uv[:, :, 1] * side + uv[:, :, 0]
    z = (unit[:, :, 2] * 1.7).clamp(-1.4, 1.4)
    val = torch.stack([w, w * z, w * z.abs()], 1)
    out = p.new_zeros(len(p), 3, side * side)
    for k, v in [
        (0, (1 - x) * (1 - y)),
        (1, x * (1 - y)),
        (side, (1 - x) * y),
        (side + 1, x * y),
    ]:
        out.scatter_add_(2, (idx + k)[:, None].expand_as(val), val * v[:, None])
    occ = out[:, 0:1]
    shape = (occ / (n[:, None, None] * 0.004)).clamp(0, 1).sqrt()
    dep = (out[:, 1:] / (occ + 0.0002 * n[:, None, None])) * shape
    rep = torch.cat([shape, dep[:, :1] * 0.8, dep[:, 1:] * 0.5], 1)
    return F.normalize(rep.flatten(1), dim=1), mid, scale, std


def samples(xyz, tri, center, diam, R, size=96, count=640):
    # A finite pinhole at ~8 diameters is closer to most calibrated captures than orthographic projection.
    d = 8.25 * diam
    fx = (size - 1) * 8.25 / 1.22
    K = xyz.new_tensor([[fx, 0, (size - 1) / 2], [0, fx, (size - 1) / 2], [0, 0, 1.0]])
    shift = xyz.new_tensor([0.0, 0.0, d])
    z, _ = raster(
        project(xyz - center, R, shift.expand(len(R), 3), K.expand(len(R), 3, 3)),
        tri,
        size,
    )
    Q = z.flatten(1)
    countpix = (Q > 0).sum(1).float()
    cdf = (Q > 0).long().cumsum(1)
    ranks = (
        (torch.arange(count, device=xyz.device) + 0.5)[None] * countpix[:, None] / count
    ).long() + 1
    pix = torch.searchsorted(cdf, ranks).clamp_max(size * size - 1)
    Z = Q.gather(1, pix)
    nx = (pix % size - (size - 1) / 2) * Z / fx
    ny = (pix // size - (size - 1) / 2) * Z / fx
    pts = torch.stack([nx, ny, Z - d], -1)
    return pts


def palette(mesh):
    if mesh.visual.kind == "texture":
        im = getattr(mesh.visual.material, "image", None)
        if im is None:
            return None
        pixels = np.asarray(im.convert("RGB"), float)[::8, ::8].reshape(-1, 3)
    elif mesh.visual.kind == "vertex":
        pixels = np.asarray(mesh.visual.vertex_colors[:, :3], float)
    else:
        return None
    pixels = pixels[(pixels.mean(1) > 20) & (pixels.mean(1) < 245)]
    if len(pixels) < 24:
        return None
    return np.median((pixels + 25) / (pixels.mean(1, keepdims=True) + 25), axis=0)
