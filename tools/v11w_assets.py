"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import math
import numpy as np
from .v11_state import require
from .v11v_refine import lathe, turn
from .v11t_surface_vote import appearance
from .v11t_icp import Surface
from .v7_data_ipd_score import symmetries

def prepare(mesh, info, dev):
    p, f, ctr, tex = appearance(mesh, dev)
    v = np.asarray(mesh.vertices)
    require(len(v) > 0 and np.isfinite(v).all() and len(f) > 0, "Invalid mesh")
    axis = lathe(v) if tex else None
    if axis is not None:
        _, n, c = axis
        mats = np.stack([turn(n, j * math.pi / 24) for j in range(48)])
        pivots = p.new_tensor(c).expand(len(mats), 3)
    else:
        mats = np.stack([np.eye(3)] + [turn(n, math.pi) for n in np.eye(3)])
        pivots = ctr.expand(len(mats), 3)
    dia = float(info["diameter"])
    require(dia > 0 and math.isfinite(dia), "Invalid metric scale")
    cad = p, f, ctr, tex, p.new_tensor(mats), pivots, dia
    S = symmetries(info, step=math.pi / 72)
    S[:, :3, 3] *= 1000.0
    return (
        cad,
        p.new_tensor(S),
        Surface(np.array(v), np.array(mesh.vertex_normals), device=dev),
    )
