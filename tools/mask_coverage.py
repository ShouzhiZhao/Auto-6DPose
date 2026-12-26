"""Append missing classes and new locations from one timed five-source frame.

All decisions use only predictions from this observation. Every extra prompt
is an original detector mask with its own class, confidence and cluster.
"""

import numpy as np

from . import mask_selection as base
from . import mask_expansion as five

LIMIT = 16
MAX_IOU = 0.50


def _masks(streams, previous):
    base.require(set(streams) == set(five.NAMES), "Expected all five detectors")
    base.require(bool(previous), "Expected the selected five-source frame")
    rows = []
    key = previous[0]["scene"], previous[0]["image"]
    shape = previous[0]["seg"]["size"]
    for name in five.NAMES:
        base._seconds(streams[name])
        for item in streams[name]:
            base.require((item["scene_id"], item["image_id"]) == key, "Mixed frames")
            base.require(item["segmentation"]["size"] == shape, "Mixed image sizes")
            row = base._adapt(item, name)
            if row is not None:
                rows.append(row)
    lookup = {five._key(row): i for i, row in enumerate(rows)}
    old = []
    for row in previous:
        base.require(
            (row["scene"], row["image"]) == key
            and row["seg"]["size"] == shape
            and five._key(row) in lookup,
            "Selected prompt is not a detection from this frame",
        )
        old.append(lookup[five._key(row)])
    return rows, old


def extend(streams, previous):
    """Return only the extra rows, without modifying either input.

    Use the entire source arrays, including proposals below per-source top-K.
    Class coverage has first claim on the budget. Otherwise spend more slots
    when the original proposals include many distinct or repeated instances.
    """
    from pycocotools import mask as coco

    rows, old = _masks(streams, previous)
    h, w = rows[0]["seg"]["size"]
    masks = coco.frPyObjects([r["seg"] for r in rows], h, w)
    iou = coco.iou(masks, masks, [0] * len(rows))
    # RLE odd runs are foreground. Avoid uint8 length limits of coco.area.
    area = np.array([sum(r["seg"]["counts"][1::2]) for r in rows], dtype=np.float64)
    oid = np.array([r["oid"] for r in rows])
    same = iou * (oid[:, None] == oid[None, :])
    score = np.array([r["score"] for r in rows])
    src = np.array([r["src"] for r in rows])
    norm = np.zeros_like(score)
    agreement = np.zeros_like(score)
    site = np.zeros_like(score)
    # One vote per detector, regardless of duplicates within that source.
    for name in five.NAMES:
        use = src == name
        if use.any():
            norm[use] = base._normalize(score[use])
            agreement += same[:, use].max(1) / len(five.NAMES)
            site += iou[:, use].max(1) / len(five.NAMES)
    prior = (0.22 + 0.78 * norm) * (0.4 + 0.6 * agreement) * (0.5 + 0.5 * site)
    peak = same[:, old].max(1)
    spatial = iou[:, old].max(1)
    # A smaller subset of an existing mask may have low IoU despite adding
    # little spatial evidence. Penalize this case only for the same CAD.
    overlap = same[:, old]
    inter = overlap * (area[:, None] + area[old][None, :]) / (1.0 + overlap)
    containment = inter.max(1) / area
    novelty = (1 - 0.45 * peak) * (1 - 0.35 * containment)
    # Keep small objects eligible. Attenuate support for isolated specks.
    support = np.minimum(1.0, np.sqrt(area / 32.0))
    utility = prior * novelty * support * (1 + 0.25 * (1 - spatial))
    order = np.argsort(-utility, kind="stable")
    represented = set(oid[old])
    eligible = peak < MAX_IOU
    chosen = []

    def take(i):
        chosen.append(i)
        represented.add(oid[i])
        eligible[:] &= same[i] < MAX_IOU

    # At most one new mask per missing predicted class on this pass.
    for i in order:
        if len(chosen) >= LIMIT:
            break
        if eligible[i] and oid[i] not in represented:
            take(i)

    clusters = len({r["cluster"] for r in previous})
    repeats = max(0, clusters - len(set(oid[old])))
    budget = min(LIMIT, len(chosen) + 2 + clusters // 6 + repeats // 3)
    # For additional locations require a competitive proposal or support
    # from another detector. Low-confidence alternatives can still qualify
    # on an uncovered part of the image.
    useful = (norm >= 0.14) | (agreement >= 0.30) | ((norm >= 0.05) & (spatial < 0.35))
    for i in order:
        if len(chosen) >= budget:
            break
        if (
            eligible[i]
            and useful[i]
            and (containment[i] < 0.80 or agreement[i] >= 0.30)
        ):
            take(i)

    start = previous[-1].get("id", len(previous) - 1) + 1
    first = max(r["cluster"] for r in previous) + 1
    return [
        dict(
            rows[i],
            id=start + j,
            cluster=first + j,
            base_id=-1,
            norm=float(norm[i]),
            prior=float(prior[i]),
            agreement=float(agreement[i]),
            site=float(site[i]),
            unified_prior=float(prior[i]),
            unified_agreement=float(agreement[i]),
            unified_site=float(site[i]),
        )
        for j, i in enumerate(chosen)
    ]
