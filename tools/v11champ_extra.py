"""Retain isolated low-scoring instance proposals without sharing associations across objects."""

from collections import defaultdict
import numpy as np
from pycocotools import mask as coco
from . import v11lm_residual as rescue, v11lm_consensus as votes


def unseen(streams, already, limit=8):
    proposals = [g for g in streams if g["src"] == "clon"]
    if not proposals:
        return []
    pp = proposals + already
    ids = np.asarray([g["oid"] for g in pp])
    masks = coco.frPyObjects([g["seg"] for g in pp], *pp[0]["seg"]["size"])
    overlap = coco.iou(masks[: len(proposals)], masks, [0] * len(masks))
    overlap *= ids[: len(proposals), None] == ids[None, :]
    best = overlap[:, len(proposals) :].max(1, initial=0.0)
    selected = []
    for j in sorted(
        range(len(proposals)), key=lambda i: (best[i], -proposals[i]["score"])
    ):
        if best[j] < 0.75 and not any(overlap[j, k] >= 0.75 for k in selected):
            selected.append(j)
            if len(selected) == limit:
                break
    return [dict(proposals[j], role="tail") for j in selected]


def plan(frame, prior, original, models, sources):
    selected = [v for v in frame if v["src"] in sources]
    recovery = rescue.offers(selected, prior, original, models, sources)
    raw = votes.select(selected, sources)
    return unseen(selected, prior + raw + recovery)
