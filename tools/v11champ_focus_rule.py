"""Bounded, single-frame prompt allocation. No object or dataset-specific branches."""

import numpy as np
from pycocotools import mask as coco
from . import v11w_masks as masks
from . import v11lm_consensus as consensus

LIMIT = 14


def choose(raw, previous, sources):
    """Allocate to independent sites, then to a second class or complementary mask.

    Keep distinct instances eligible, even for a source with many detections
    for one class. A high mask overlap with a different label is not a duplicate.
    """
    all_rows = [g for g in raw if g["src"] in sources]
    if not all_rows:
        return []
    pp = all_rows + previous
    n = len(all_rows)
    rle = coco.frPyObjects([g["seg"] for g in pp], *pp[0]["seg"]["size"])
    iou = coco.iou(rle[:n], rle, [0] * len(pp))
    labels = np.array([v["oid"] for v in pp])
    names = np.array([v["src"] for v in all_rows])
    same = iou * (labels[:n, None] == labels[None, :])
    score = np.array([g["score"] for g in all_rows])
    area = np.array([sum(g["seg"]["counts"][1::2]) for g in all_rows])
    agree = np.zeros(n)
    site = np.zeros(n)
    strength = np.zeros(n)
    for name in sources:
        ids = names == name
        if not ids.any():
            continue
        agree += same[:, :n][:, ids].max(1) / len(sources)
        site += iou[:, :n][:, ids].max(1) / len(sources)
        strength[ids] = masks._normalize(score[ids])
    covered = same[:, n:].max(1, initial=0.0)
    other = (iou[:, :n] - same[:, :n]).max(1, initial=0.0)
    valid = (area > 32) & (area < 0.7 * np.prod(all_rows[0]["seg"]["size"]))
    # Independent high-confidence poses can move a consensus even at a known
    # site. In the remaining places favor new locations corroborated in 2D.
    raw_prior = (0.18 + 0.82 * strength) * (0.36 + 0.64 * agree) * (0.6 + 0.4 * site)
    novelty = (
        (1.0 - 0.85 * covered)
        * (0.4 + 0.6 * site)
        * (0.4 + 0.6 * strength)
        * (0.65 + 0.35 * other)
    )
    peak = raw_prior.copy()
    tail = novelty.copy()
    picked = []
    for i in range(LIMIT):
        order = peak if i % 3 else tail
        util = np.where(valid, order, -1.0)
        j = int(util.argmax())
        if util[j] < 0.015:
            break
        picked.append(j)
        valid &= same[:, j] < 0.80
        peak *= 1 - 0.6 * iou[:, j]
        tail *= 1 - 0.85 * same[:, j]
    return [
        dict(
            all_rows[j],
            id=i,
            unified_prior=float(raw_prior[j]),
            cluster=i,
            role="new" if covered[j] < 0.5 else "existing",
            site=float(site[j]),
        )
        for i, j in enumerate(picked)
    ]
