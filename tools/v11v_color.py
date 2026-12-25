"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from . import v11v_refine as base
from .v11v_phase import render_crops
from .v11f_roles_model import _local

def affinity(rgb, w):
    """Compare shape-aligned images, correcting for intensity and smooth shadows."""
    denom = w.sum((-1, -2), keepdim=True).clamp_min(1)

    def normalize(x):
        a = x - (x * w).sum((-1, -2), keepdim=True) / denom
        rms = ((a.square() * w).sum((-1, -2), keepdim=True) / denom + 0.002).sqrt()
        return (a / rms).clamp(-2.8, 2.8)

    def blur(x, n):
        return F.avg_pool2d(x, n, 1, n // 2)

    weights = blur(w, 3)
    low = blur(w * rgb, 3) / weights.clamp_min(0.08)
    coarse = blur(w * rgb, 11) / blur(w, 11).clamp_min(0.08)
    chroma = (low - low.mean(1, keepdim=True)) / (low.mean(1, keepdim=True) + 0.18)
    return torch.cat([normalize(low), normalize(chroma), normalize(low - coarse)], 1)


def pair_scores(template, observed, w):
    # Use identical supports and spatial shifts for both sides. Optimize over
    # a small integer registration nuisance, but never change the depth fit.
    a, b = affinity(template, w), affinity(observed, w)
    denom = w.sum((-1, -2)).clamp_min(1)
    scores = []
    for i, j in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]:
        mask = w * w.roll((i, j), (-2, -1))
        shifted = b.roll((i, j), (-2, -1))
        num = (a * shifted * mask).sum((-1, -2))
        v = (a.square() * mask).sum((-1, -2))
        u = (shifted.square() * mask).sum((-1, -2))
        ncc = num / ((v + denom * 0.03) * (u + denom * 0.03)).sqrt()
        scores.append(ncc.reshape(len(w), 3, 3).mean(-1) - (0.012 if i or j else 0))
    stack = torch.stack(scores)
    best = stack.mean(-1).argmax(0)
    return stack[best, torch.arange(len(w), device=w.device)]


SIDE = 80


crop80 = _local(base.crop, SIDE=SIDE)


def verify(cad, frame, R, t):
    p, f, c, tex, A, pivots, d = cad
    rs = R @ A
    ts = t + ((R - rs) @ pivots[..., None]).squeeze(-1)
    rgb, obs, K = crop80(frame, R @ c + t, d)
    pred, z = render_crops(p, f, tex, rs, ts, K[None], SIDE)
    visible = z > 0
    err = obs - z
    scale = (obs * 0.0035 + 1.5).clamp(3.0, 7.0)
    valid = visible & (obs > 0) & (err > -2.5 * scale)
    weight = valid / (1 + (err / scale).square())

    def mass(x):
        return x.sum((1, 2, 3))

    w = (
        (weight * weight[:1]).sqrt()
        * (err.abs() < 3.5 * scale)
        * (err[:1].abs() < 3.5 * scale)
    )
    coverage = mass(weight) / mass(valid).clamp_min(1)
    shape = mass(visible & visible[:1]) / mass(visible | visible[:1]).clamp_min(1)
    ok = (
        (shape > 0.855)
        & (mass(w) > 90)
        & (mass(w) > 0.75 * mass(w[:1]))
        & (coverage >= coverage[0] - 0.04)
    )
    ok[0] = False
    if not ok.any():
        return R, t, False
    ids = torch.where(ok)[0]
    weights = w[ids]
    # Do not measure texture on the contour of the overlap mask.
    weights = weights * (F.avg_pool2d((weights > 0).float(), 3, 1, 1) > 0.85)
    both = torch.cat([weights, weights])
    observed = rgb.permute(2, 0, 1)[None].expand(len(both), -1, -1, -1)
    templates = torch.cat([pred[ids], pred[:1].expand(len(ids), -1, -1, -1)])
    new, old = pair_scores(templates, observed, both).chunk(2)
    gain = new - old
    detail = gain[:, 2]
    delta = (gain * gain.new_tensor([0.27, 0.26, 0.47])).sum(1)
    improvement = delta + 0.5 * (coverage[ids] - coverage[0])
    allow = (
        ((gain > 0.015).sum(1) >= 2)
        & (improvement > 0.063)
        & (detail > -0.008)
        & (mass(weights) > 75)
        & (new.mean(1) > 0.115)
    )
    j = improvement.masked_fill(~allow, -torch.inf).argmax()
    if not allow[j]:
        return R, t, False
    return rs[ids[j]], ts[ids[j]], True
