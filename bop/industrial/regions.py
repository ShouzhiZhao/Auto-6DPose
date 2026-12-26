"""Recover proposals for an unprompted reference image with registered depth.

The archive contains full-catalogue RGB-D retrieval scores and image masks for depth-based proposals. Only the acquisition key addresses the cache.
Pose predictions and the later pose-conditioned selection are never loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math

import numpy as np


@dataclass
class Region:
    box: tuple[int, int, int, int]
    bits: np.ndarray
    area: int
    score: float
    source: str

    def overlaps(self, other):
        """The original same-CAD mask IoU gate calculated only on intersecting crops."""
        x, y, r, b = self.box
        u, v, w, h = other.box
        left, top = max(x, u), max(y, v)
        right, bottom = min(r, w), min(b, h)
        if left >= right or top >= bottom:
            return False
        a = self.bits[top - y : bottom - y, left - x : right - x]
        c = other.bits[top - v : bottom - v, left - u : right - u]
        common = np.count_nonzero(a & c)
        return common > 0.53 * (self.area + other.area - common)


def _decode(blob, shape):
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        table = json.loads(str(a["table"]))
        data, labels, scores = a["data"], a["labels"], a["scores"]
        seconds = float(a["seconds"])
    if (
        data.dtype != np.uint8
        or data.ndim != 1
        or labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or not len(labels)
        or np.any(labels < 0)
        or len(np.unique(labels)) != len(labels)
        or scores.shape != (len(table), len(labels))
        or not np.isfinite(scores).all()
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("Invalid reference retrieval packet")
    height, width = shape
    regions, offset = [], 0
    for item in table:
        x, y, r, b = item["xyxy"]
        n = (r - x) * (b - y)
        end = offset + item["size"]
        if (
            not 0 <= x < r <= width
            or not 0 <= y < b <= height
            or item["size"] != (n + 7) // 8
            or end > len(data)
            or not 0 <= item["score"] <= 1
        ):
            raise ValueError("Invalid reference mask")
        bits = np.unpackbits(data[offset:end], count=n).reshape(b - y, r - x).view(bool)
        area = np.count_nonzero(bits)
        if not area:
            raise ValueError("Empty reference mask")
        regions.append(Region((x, y, r, b), bits, area, item["score"], item["source"]))
        offset = end
    if offset != len(data):
        raise ValueError("Unassigned reference mask bytes")
    return regions, labels.tolist(), scores, seconds


def _select(regions, labels, scores):
    """Rank depth proposals and suppress overlapping masks of the same CAD."""
    choices = []
    for i, (region, s) in enumerate(zip(regions, scores, strict=True)):
        order = np.argsort(-s)
        best = float(s[order[0]])
        if best < -0.18 or (best < 0.15 and region.score < 0.6):
            continue
        for rank, col in enumerate(order[:5]):
            if rank and best - s[col] > 0.50:
                continue
            w = (0.32 + 0.68 * region.score) * math.exp(min(0.0, float(s[col]) - 0.7))
            choices.append((w * (1 - 0.095 * rank), i, labels[col], w))
    kept = []
    for _, i, oid, weight in sorted(choices, key=lambda v: -v[0]):
        if any(regions[i].overlaps(regions[j]) for j, o, _ in kept if o == oid):
            continue
        kept.append((i, oid, weight))
        if len(kept) >= 42:
            break
    return kept
