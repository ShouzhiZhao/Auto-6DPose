"""Image-only residual checks for single-camera poses, mm and row-major rotations.

An object can receive support from at most one location per segmentation source.
All camera measurements are from the current RGB image, including during
distance correction. The only Z buffer is a CAD projection at the submitted pose.
"""

from __future__ import annotations

from collections import defaultdict, Counter
import math
import numpy as np
import torch
import torch.nn.functional as F

from auto6d import appearance

S = appearance.SIDE


def vector(value):
    if isinstance(value, str):
        return np.fromstring(value, sep=" ")
    return np.asarray(value, dtype=np.float64).ravel()


def update(row, rot, t):
    out = row.copy()
    for key, arr in [("R", rot), ("t", t)]:
        if arr is not None:
            q = arr.detach().flatten().tolist()
            out[key] = " ".join(map(str, q)) if isinstance(row[key], str) else q
    return out


def observed_mask(view, indices, z, origin, step):
    """Pick one mask per source; require overlap around a shared physical site."""
    h, w = view.rgb.shape[:2]
    y, x = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    u = np.rint(x * step + origin[0]).astype("i")
    v = np.rint(y * step + origin[1]).astype("i")
    valid = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
    vv = np.clip(v, 0, h - 1)
    uu = np.clip(u, 0, w - 1)
    fg = (z > 0).cpu().numpy() & valid
    area = int(fg.sum())
    if area < 250:
        return None
    src = {}
    for j in indices:
        det = view.detections[j]
        q = det.mask[vv[::4, ::4], uu[::4, ::4]] & valid[::4, ::4]
        hit = (q & fg[::4, ::4]).sum() * 16
        if hit < 0.22 * area:
            continue
        native = np.count_nonzero(det.mask) / (step * step)
        fit = 2 * hit / (area + native)
        merit = fit * (0.88 + 0.12 * min(1.0, det.score))
        if fit >= 0.45 and merit > src.get(det.source, (0,))[0]:
            src[det.source] = (merit, j)
    if len(src) < 2:
        return None
    ranked = sorted(src.values(), key=lambda item: -item[0])
    selected = []
    for _, j in ranked:
        obs = view.detections[j].mask[vv, uu] & valid
        if selected and (obs & selected[0]).sum() < 0.56 * (obs | selected[0]).sum():
            continue
        selected.append(obs)
    if len(selected) < 2:
        return None
    counts = np.stack(selected).sum(0).astype("f")
    target = z.new_tensor(counts / len(selected))
    if not bool(2 * (target * (z > 0)).sum() > 0.54 * (area + target.sum())):
        return None
    return target, len(selected)
