"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from pose6d import v11f_render as render

def render_crops(p, f, tex, R, t, K, side):
    """Return NCHW appearance and optical depth in the units of the input poses."""
    n = len(t)
    project = render.project(p, R, t, K)
    z, idx = render.raster(project, f, side)
    pix = torch.arange(side, device=p.device)
    v, u = torch.meshgrid(pix, pix, indexing="ij")
    tri = f[idx.long().clamp_min(0)]
    loc = project[torch.arange(n, device=p.device)[:, None, None, None], tri]
    bary = render.barycentric(loc, tri, u, v)
    col = render._color(tex, tri, bary).permute(0, 3, 1, 2).contiguous()
    return col * (idx[:, None] >= 0), z[:, None]
