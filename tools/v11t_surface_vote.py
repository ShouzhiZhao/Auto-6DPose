"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import numpy as np
import torch

def ten(value, dev):
    return torch.as_tensor(value, dtype=torch.float32, device=dev)


def appearance(mesh, dev):
    points = ten(np.array(mesh.vertices), dev)
    faces = torch.tensor(np.array(mesh.faces), device=dev, dtype=torch.long)
    center = (points.amin(0) + points.amax(0)) / 2
    tex = {}
    vis = mesh.visual
    if vis.kind == "texture" and vis.uv is not None:
        img = getattr(vis.material, "image", None)
        if img is not None:
            tex = dict(
                uv_map=ten(np.asarray(vis.uv), dev)[None],
                texture=ten(np.array(img.convert("RGB")), dev)
                .permute(2, 0, 1)[None]
                .contiguous()
                / 255,
            )
    elif vis.kind == "vertex":
        tex = dict(vertex_rgb=ten(np.array(vis.vertex_colors[:, :3]), dev)[None] / 255)
    return points, faces, center, tex
