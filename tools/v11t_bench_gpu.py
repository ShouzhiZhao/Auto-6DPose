"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import io
import numpy as np
import torch
from .v11_state import require

FIELDS = dict(
    mode_R="R",
    mode_t="t",
    mode_valid="valid",
    mode_probs="score",
    selected_mode="selected",
    coarse_R="coarse_R",
    coarse_t="coarse_t",
    parent_probs="parent_score",
    parent_selected="parent_selected",
    ranking_logit="ranking_logit",
    parent_ranking_logit="parent_ranking_logit",
    p_hit="p_hit",
    parent_p_hit="parent_p_hit",
    polish_accept="polish_accept",
)


def packet(rows, start):
    raw = {}
    for key, field in FIELDS.items():
        v = torch.stack([r[field] for r in rows])
        raw[key] = v.float() if v.is_floating_point() else v
    live = raw["mode_valid"]
    require(
        live.dtype == torch.bool and live.shape == (len(rows), 128),
        "Invalid survivor mask",
    )
    for key in ("selected_mode", "parent_selected"):
        z = raw[key]
        require(z.dtype == torch.long and z.shape == (len(rows),), "Selected shape")
        require(
            torch.equal(live.gather(1, z.clamp_min(0)[:, None]).flatten(), live.any(1)),
            "Selected invalid mode",
        )
        raw[key] = torch.where(live.any(1), z, -1)
    for k, v in raw.items():
        if v.is_floating_point():
            require(v.is_cuda and torch.isfinite(v[live]).all(), "Nonfinite valid slot")
    a = {k: v.cpu().numpy() for k, v in raw.items()}
    a["idx"] = np.arange(start, start + len(rows), dtype="i8")
    fp = io.BytesIO()
    np.savez(fp, **a)
    return fp.getvalue()
