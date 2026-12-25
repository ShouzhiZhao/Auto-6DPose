"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch

def rerank(scores, t, diameter):
    # Scores sorted stably. Only predecessors contribute. A chain of nearby
    # proposals cannot suppress a far-away instance through a greedy update.
    ids = scores.argsort(descending=True, stable=True)
    gap = (t[ids, None] - t[ids][None]).norm(dim=-1) / diameter
    lower = torch.ones_like(gap, dtype=torch.bool).tril(-1)
    nearest = gap.masked_fill(~lower, torch.inf).amin(1)
    # At near-coincident centres retain a low-scoring alternative to handle
    # orientation ambiguity. Restore the original prior for separated centres.
    f = ((nearest - 0.07) / 0.15).clamp(0, 1)
    keep = 0.06 + 0.94 * f.square() * (3 - 2 * f)
    out = scores.clone()
    out[ids] *= keep
    return out
