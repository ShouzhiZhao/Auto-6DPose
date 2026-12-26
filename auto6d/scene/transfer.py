"""Extract symmetry-aware centers for RGB scene competition."""

import numpy as np


def points(rows, bank):
    label = np.array([p[0] for p in rows])
    score = np.array([p[1] for p in rows])
    R = np.array([np.asarray(p[2]) for p in rows]).reshape(-1, 3, 3)
    T = np.array([np.asarray(p[3]) for p in rows]).reshape(-1, 3)
    C = (R @ np.stack([bank[o].mid for o in label])[:, :, None])[..., 0] + T
    return label, score, R, C
