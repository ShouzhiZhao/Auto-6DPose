"""Calibrate a scale from current CAD evidence and softly penalize colliding masks.
No directory-level statistic or cross-frame information enters this function.
"""

import numpy as np
import math, torch
import torch.nn.functional as F
from collections import defaultdict
from pose6d import v11f_render as render


def ownership(obs, rows, dev):
    v = obs.views[0]
    h, w = v.rgb.shape[:2]
    side = 224
    labels = [p["obj_id"] for p in rows]
    y = torch.tensor(labels, device=dev)
    score = torch.tensor([p["score"] for p in rows], device=dev)
    # Keep a common pixel lattice. Areas outside the image cannot cast votes.
    s = side / max(h, w)
    K = torch.tensor(v.K, dtype=torch.float32, device=dev)
    K[:2] *= s
    K[:2, 2] += 0.5 * (s - 1)
    A = torch.tensor([p["R"] for p in rows], device=dev).reshape(-1, 3, 3)
    b = torch.tensor([p["t"] for p in rows], device=dev)
    buffer = torch.zeros((len(rows), side, side), dtype=torch.bool, device=dev)
    for o in dict.fromkeys(labels):
        mesh = obs.models[o][0]
        x = K.new_tensor(np.asarray(mesh.vertices))
        f = torch.as_tensor(np.array(mesh.faces), device=dev, dtype=torch.int32)
        ids = [i for i, k in enumerate(labels) if k == o]
        n = max(1, 2000000 // len(x))
        for j in range(0, len(ids), n):
            q = ids[j : j + n]
            z = render.raster(
                render.project(x, A[q], b[q], K[None].expand(len(q), -1, -1)), f, side
            )[0]
            buffer[q] = z > 0
    xx = ((np.arange(side) + 0.5) / s).astype(int)
    m = K.new_tensor(
        np.stack(
            [
                d.mask[np.ix_(xx.clip(max=h - 1), xx.clip(max=w - 1))]
                for d in v.detections
            ]
        )
    )
    crop = K.new_tensor((xx[:, None] < h) & (xx[None] < w))
    m *= crop
    p = buffer.float() * crop
    expand = lambda x: F.max_pool2d(x, 3, 1, 1)
    pm = expand(p)
    mask = m.flatten(1)
    obj = p.flatten(1)
    edge = (m + expand(-m)).flatten(1)
    band = (pm + expand(-p)).flatten(1)
    area = mask.sum(1)
    support = obj @ mask.T
    coverage = (support / (0.55 * obj.sum(1, keepdim=True)).clamp_min(1)).clamp_max(1)
    inside = (pm.flatten(1) @ mask.T) / area.clamp_min(1)
    contour = (band @ edge.T) / edge.sum(1).clamp_min(1)
    strength = (0.37 * inside + 0.46 * contour + 0.17 * coverage) * (
        inside / 0.7
    ).clamp_max(1)
    det = torch.tensor([d.oid for d in v.detections], device=dev)
    match = (y[:, None] == det) & (support > 0)
    strength *= match
    preference = strength * (
        0.65 + 0.35 * K.new_tensor([d.score for d in v.detections]).clamp(0, 1).sqrt()
    )
    anchor = preference.argmax(1)
    fit = strength.gather(1, anchor[:, None]).squeeze(1)
    src = defaultdict(list)
    for j, d in enumerate(v.detections):
        src[d.source].append(j)
    votes = torch.stack([preference[:, indices].amax(1) for indices in src.values()], 1)
    agree = (votes.sum(1) - votes.amax(1)) / max(1, len(src) - 1)

    def overlap(x):
        g = x @ x.T
        size = x.sum(1)
        return g / (size[:, None] + size - g).clamp_min(1)

    def ramp(x, lo, hi):
        x = ((x - lo) / (hi - lo)).clamp(0, 1)
        return x * x * (3 - 2 * x)

    same = y[:, None] == y
    common = ramp(overlap(mask[anchor]), 0.40, 0.85) * ramp(overlap(obj), 0.32, 0.75)
    common *= (fit > 0)[:, None] & (fit > 0)
    prior = score * torch.exp(1.25 * (fit - 0.60) + 0.65 * (agree - 0.40))
    larger = prior[None] > prior[:, None]
    equal = (prior[None] == prior[:, None]) & torch.ones_like(same).tril(-1)
    confidence = ramp(prior, 0.02, 0.32) * ramp(fit, 0.25, 0.65)
    margin = (prior[None] - prior[:, None]) / (prior[None] + prior[:, None] + 0.025)
    dup = (common * same * (larger | equal) * confidence).amax(1)
    alt = (common * (~same) * ramp(margin, 0.04, 0.52) * confidence).amax(1)
    return torch.stack([fit, agree, -1.65 * dup - 1.25 * alt], 1).cpu().numpy()
