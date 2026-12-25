"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from . import v11v_tless as base

def _cosine(R, T):
    return ((R * T).sum(dim=(-1, -2)) - 1) * 0.5


def _visible(z, sensor, edges, sigma):
    """Depth and contour evidence with a bounded common Z nuisance offset.

    The offset influences only the residual check, never a submitted pose.
    """
    fg = z > 0
    valid = fg & (sensor > 0)
    delta = sensor - z
    rim = fg & ((-base._max(-z) == 0) | (base._max(z) - z > 2.5 * sigma))
    interior = valid & ~rim
    weight = (interior & (delta.abs() < 3 * sigma)) / (
        1 + (delta / (1.5 * sigma)).square()
    )
    bias = (base._sum(weight * delta) / (base._sum(weight) + 80)).clamp(-4, 4)[
        :, None, None
    ]
    residual = (delta - bias) / sigma
    near = valid & (residual.abs() < 3)
    visible = valid & (residual >= -3)
    # A closer occluder is neutral. Predicting a surface in measured free
    # space is evidence against that orientation, even through small holes.
    cost = ((residual - 2) / 2).clamp(0, 1)
    match = 1 / (1 + (residual / 1.45).square())
    support = visible * (match - cost)
    edge = rim * base._max(near.float())
    precision = base._sum(edge * edges) / (base._sum(edge) + 8)
    area = base._sum(fg).clamp_min(1)
    return dict(
        fg=fg,
        visible=visible,
        near=near,
        z=z + bias,
        support=support,
        fit=base._sum(support) / base._sum(visible).clamp_min(1),
        free=base._sum(visible * cost) / base._sum(visible).clamp_min(1),
        count=base._sum(near),
        coverage=base._sum(near) / area,
        edge=edge,
        precision=precision,
    )


def _gain(original, alternative, depth, edges, ratio):
    sigma = (1.5 + 0.003 * depth).clamp(2, 6)
    a = _visible(original, depth, edges, sigma)
    b = _visible(alternative, depth, edges, sigma)
    # Compare the same measured edges in both directions. Do not let a
    # hypothesis improve recall by hiding part of its own contour.
    evidence = edges * base._max((a["near"] | b["near"]).float())
    reverse = base._sum(evidence * (base._max(b["edge"]) - base._max(a["edge"])))
    reverse = reverse / (base._sum(evidence) + 16)
    forward = b["precision"] - a["precision"]
    contour = 0.5 * (forward + reverse)
    # Restrict the comparison to observable differences. A one-sided patch
    # must be away from the other's silhouette to tolerate registration noise.
    common = a["fg"] & b["fg"] & ((a["z"] - b["z"]).abs() > 1.5 * sigma)
    exclusive = (a["fg"] & (base._max(b["fg"].float(), 2) == 0)) | (
        b["fg"] & (base._max(a["fg"].float(), 2) == 0)
    )
    changed = (common | exclusive) & (a["visible"] | b["visible"])
    count = base._sum(changed)
    margin = base._sum(changed * (b["support"] - a["support"])) / (count + 48)
    fit = b["fit"] - a["fit"]
    # A strong alternative still needs positive sensor evidence. Unobserved
    # surfaces, ambiguous edges and exact ties retain the original slot.
    win = (
        ((margin > 0.085) & (fit > -0.04) & (contour > -0.035))
        | ((fit > 0.028) & (margin > 0.02) & (contour > -0.012))
        | ((contour > 0.035) & (margin > -0.01) & (fit > -0.005))
    )
    safe = (
        (count >= 24)
        & (b["count"] >= 96)
        & (b["coverage"] >= 0.16)
        & (b["count"] >= 0.85 * a["count"])
        & (b["fit"] > 0.15)
        & (b["free"] <= a["free"] + 0.035)
        & (forward > -0.065)
        & (reverse > -0.065)
    )
    merit = 0.55 * margin + 0.65 * contour + fit + 0.025 * ratio.log().clamp(0, 2)
    return merit.masked_fill(~(win & safe), -torch.inf)
