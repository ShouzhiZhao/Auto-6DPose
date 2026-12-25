"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from . import v11v_tless as geometry

def _measure(model, z, gray, mask):
    """Measure mask coverage, visible depth, free space and measured rims."""
    sigma = 1.65 + 0.0028 * model
    delta = z - model
    fg = model > 0
    sensed = z > 0
    visible = fg & sensed & (delta >= -3.0 * sigma)
    near = visible & (delta < 3 * sigma)
    total = geometry._sum
    count = total(visible)
    support = visible / (1 + (delta / (1.35 * sigma)).square())
    free = total(visible * ((delta / sigma - 2.0) / 2.5).clamp(0, 1)) / (count + 12.0)
    fit_z = total(support) / (count + 12.0)
    area = total(mask * sensed)
    recall = total(support * mask) / (area + 12.0)
    silhouette = 2 * total(visible * mask) / (count + area + 20.0)
    edge = geometry._sensor_edges(z, gray)
    contour = fg & (
        (-geometry._max(-model) == 0) | (geometry._max(model) - model > 2.5 * sigma)
    )
    rim = contour * geometry._max(near.float())
    boundary = total(rim * edge) / (total(rim) + 8.0)
    merit = (
        0.43 * fit_z + 0.25 * recall + 0.18 * silhouette + 0.14 * boundary - 0.35 * free
    )
    return torch.stack(
        (
            merit,
            fit_z,
            recall,
            free,
            boundary,
            total(near),
            total(near) / total(fg).clamp_min(1),
        ),
        1,
    )
