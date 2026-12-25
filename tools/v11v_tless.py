"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from torch.nn import functional as F

def _max(x, radius=1):
    return F.max_pool2d(x[:, None], 2 * radius + 1, 1, radius)[:, 0]


def _sensor_edges(depth, gray):
    """Near a depth jump or a strong intensity transition, with two pixels of slack."""
    lo = -_max(torch.where(depth > 0, -depth, -1e5))
    hi = _max(depth)
    # Invalid depth alone is not evidence of an object boundary.
    z = ((hi - lo - 4.0) / 10.0).clamp(0, 1)
    contrast = _max(gray) + _max(-gray)
    color = ((contrast - 0.055) / 0.15).clamp(0, 1)
    return _max(torch.maximum(z, 0.85 * color), 2)


def _sum(x):
    return x.sum((-2, -1), dtype=torch.float32)


def _relief(delta, valid, sigma, span=6):
    """Compare measured and predicted depth differences along short baselines.

    These differences cancel a shared optical-depth bias. Only compare rays
    supported by the measured surface at both ends, never through an occluder.
    """
    total = count = 0
    for axis in (-2, -1):
        if delta.shape[axis] <= span:
            continue
        size = delta.shape[axis] - span
        a = delta.narrow(axis, 0, size)
        b = delta.narrow(axis, span, size)
        keep = valid.narrow(axis, 0, size) & valid.narrow(axis, span, size)
        scale = sigma.narrow(axis, 0, size)
        total = total + _sum(keep / (1 + ((a - b) / scale).square()))
        count = count + _sum(keep)
    # Shrink an unreliable estimate toward neutral.
    return (total - 0.70 * count) / (count + 128.0)


def _evidence(model, depth, edges):
    """Return bounded changes to prior log odds, one per rendered hypothesis."""
    fg = model > 0
    valid = fg & (depth > 0)
    # Allow for range-dependent quantization and a small registration error.
    sigma = 1.8 + 0.003 * model
    diff = depth - model
    occluded = diff < -2.75 * sigma
    visible = valid & ~occluded
    match = 1 / (1 + (diff / (1.55 * sigma)).square())

    # Include the near side of internal depth steps, e.g. rims of holes.
    boundary = fg & ((-_max(-model) == 0) | (_max(model) - model > 2 * sigma))
    weight = 1.0 - 0.75 * boundary.float()
    seen = visible * weight
    n = _sum(seen)
    # A reading farther away is evidence of free space in front of the sensor.
    # The opposite sign, a nearer obstacle, must not incur this penalty.
    conflict = ((diff / sigma - 2.0) / 2.5).clamp(0, 1)
    fit = _sum(seen * (match - 0.62)) / (n + 64.0)
    free = _sum(seen * conflict) / (n + 64.0)
    near = visible & (diff.abs() < 2.75 * sigma)
    rim = boundary * _max(near.float(), 2)
    contour = _sum(rim * (edges - 0.5)) / (_sum(rim) + 32.0)
    slope = _relief(diff, near & ~boundary, sigma)

    # Tolerate substantial occlusion. A projection hidden almost entirely
    # behind measured surfaces has little evidence to support a detection.
    known = _sum(valid)
    buried = (1.0 - _sum(visible) / (0.16 * known).clamp_min(1)).clamp(0, 1)
    coverage = (known / (0.35 * _sum(fg)).clamp_min(1)).clamp(0, 1)
    trust = coverage * ((known - 32.0) / 128.0).clamp(0, 1)
    change = 1.1 * fit - free + 0.85 * contour + 0.6 * slope - 0.9 * buried
    return trust * change.clamp(-1.6, 1.0)
