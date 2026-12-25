"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation

def symmetries(info, step=0.01):
    """BOP transform composition and angular step. Offsets converted mm -> m."""
    discrete = [np.eye(4)] + [
        np.array(v, dtype="d", copy=True).reshape(4, 4) for v in info.get("symmetries_discrete", ())
    ]
    for item in discrete:
        item[:3, 3] *= 0.001
    cont = []
    for group in info.get("symmetries_continuous", ()):
        axis = np.asarray(group["axis"], "d")
        axis = axis / np.linalg.norm(axis)
        pos = np.asarray(group["offset"], "d") * 0.001
        n = int(np.ceil(np.pi / step))
        for R in Rotation.from_rotvec(
            axis[None, :] * (np.arange(n) * 2 * np.pi / n)[:, None]
        ).as_matrix():
            A = np.eye(4)
            A[:3, :3] = R
            A[:3, 3] = pos - R @ pos
            cont.append(A)
    if not cont:
        cont = [np.eye(4)]
    return np.stack([c @ d for d in discrete for c in cont])
