"""Rescue independent detector proposals that were suppressed before pose estimation.

Single sensor, no target list and no per-object table. Kept prompts enter the
same RGB-D network, verifier and projection refinement as the main path.
"""

from collections import defaultdict
import numpy as np


def novel(rows, previous, *, sources=("spot",), limit=8):
    """At most one source winner per CAD and detector. Keep cross-label overlaps."""
    from pycocotools import mask as coco

    if limit <= 0 or not rows:
        return []
    winners = {}
    for j, g in enumerate(rows):
        if g["src"] not in sources:
            continue
        k = (g["src"], g["oid"])
        if k not in winners or g["score"] > rows[winners[k]]["score"]:
            winners[k] = j
    ids = list(winners.values())
    if not ids:
        return []
    pp = [rows[j] for j in ids] + previous
    h, w = pp[0]["seg"]["size"]
    if any(
        g["seg"]["size"] != [h, w]
        or (g["image"], g["scene"]) != (pp[0]["image"], pp[0]["scene"])
        for g in pp
    ):
        raise ValueError("Mixed sensor frames")
    rle = coco.frPyObjects([g["seg"] for g in pp], h, w)
    mat = coco.iou(rle[: len(ids)], rle, [0] * len(pp))
    oid = np.asarray([g["oid"] for g in pp])
    same = mat * (oid[: len(ids), None] == oid[None, :])
    visible = same[:, len(ids) :].max(1, initial=0)
    candidates = []
    for j in sorted(
        range(len(ids)), key=lambda k: (sources.index(pp[k]["src"]), -pp[k]["score"])
    ):
        if visible[j] < 0.5 and not any(same[j, k] >= 0.5 for k in candidates):
            candidates.append(j)
            if len(candidates) >= limit:
                break
    return [ids[k] for k in candidates]


def extend(bank, frame, rows, pred, dev, base):
    """Return both the original and refined extension, for a locked ablation."""
    from . import v11w_plus_post as post, v11polish as polish, v11roll3_fuse as merge

    if not rows:
        return base, base
    # Detector confidence is weak on this tail. Keep an independent floor and
    # rely on the network's absolute hit quality and the full-frame depth check.
    batch = [
        dict(g, cluster=k, unified_prior=0.5 + 0.5 * min(1.0, g["score"]))
        for k, g in enumerate(rows)
    ]
    poses = post.solve_frame(bank, frame, batch, pred, dev)
    refined, _ = polish.refine(bank.frame(*frame), bank, poses)
    merged, _ = merge.fuse(base, refined, bank)
    return merged, refined
