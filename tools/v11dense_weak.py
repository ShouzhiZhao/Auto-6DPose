"""Read a single observation's RLE proposals. No labels, poses, frame lists or CAD exceptions.

The dense gate counts independent source votes, not duplicate prompts. It
does not rescue unsupported solitary prompts, and it never produces a pose.
"""

from collections import Counter

import numpy as np
from pycocotools import mask as coco

SOURCES = ("spot", "sam6d", "cnos", "muse", "nids", "noctis", "clon")
MIN_AREA = 64
SITE_IOU = 0.50
MIN_VOTES = 4
MIN_SITES = 10
MIN_CANDIDATES = 24


def _evidence(raw, used=()):
    n = len(raw)
    all_rows = list(raw) + list(used)
    shape = tuple(raw[0]["seg"]["size"])
    key = (raw[0]["scene"], raw[0]["image"])
    if any(
        tuple(g["seg"]["size"]) != shape or (g["scene"], g["image"]) != key
        for g in all_rows
    ):
        raise ValueError("One image and resolution required")
    src = np.asarray([g["src"] for g in raw])
    if not set(src) <= set(SOURCES):
        raise ValueError("Unknown raw source")
    area = np.asarray([sum(g["seg"]["counts"][1::2]) for g in raw])
    oid = np.asarray([g["oid"] for g in all_rows])
    scores = np.asarray([g["score"] for g in raw])
    masks = coco.frPyObjects([g["seg"] for g in all_rows], *shape)
    iou = coco.iou(masks[:n], masks, [0] * len(masks))
    same = iou * (oid[:n, None] == oid[None])
    site = np.zeros((n, len(SOURCES)))
    associated = np.zeros_like(site)
    winner = np.zeros_like(site, dtype=oid.dtype)
    for k, name in enumerate(SOURCES):
        cols = np.flatnonzero(src == name)
        if not len(cols):
            continue
        nearby = iou[:, cols]
        site[:, k] = nearby.max(1)
        associated[:, k] = same[:, cols].max(1)
        top = np.where(nearby >= SITE_IOU, scores[cols], -np.inf).argmax(1)
        winner[:, k] = oid[cols[top]]
    return oid, area, iou, same, site, associated, winner


def _counts(ev, shape):
    oid, area, iou, _, site, associated, winner = ev
    valid = site >= SITE_IOU
    location = valid.sum(1)
    winners = (valid & (winner == oid[: len(area), None])).sum(1)
    support = (associated >= SITE_IOU).sum(1)
    # Three-vote sites participate in the original geometric suppression.
    active = (area >= MIN_AREA) & (area < 0.50 * shape[0] * shape[1]) & (location >= 3)
    order = sorted(
        np.flatnonzero(active),
        key=lambda j: (
            -location[j],
            -winners[j],
            -support[j],
            -site[j].sum(),
            -associated[j].sum(),
            j,
        ),
    )
    counts = Counter()
    for j in order:
        if not active[j]:
            continue
        active &= iou[j, : len(active)] < SITE_IOU
        label, votes = Counter(winner[j, valid[j]].tolist()).most_common(1)[0]
        if votes >= MIN_VOTES and 2 * votes > location[j]:
            counts[int(label)] += 1
    return dict(counts)


def site_counts(raw):
    """Count disjoint positions for each majority class before any pose work."""
    if not raw:
        return {}
    return _counts(_evidence(raw), raw[0]["seg"]["size"])


def trigger(raw):
    """Return CAD identifiers and their counts only when the density gate opens."""
    return {oid: n for oid, n in site_counts(raw).items() if n >= MIN_SITES}


def possible(raw, used):
    """Safe linear early rejection, before materializing an IoU matrix."""
    if len(raw) < MIN_CANDIDATES or not used:
        return False
    used_labels = {g["oid"] for g in used}
    n = Counter(g["oid"] for g in raw if g["oid"] in used_labels)
    labels = {k for k, count in n.items() if count >= MIN_CANDIDATES}
    if not labels:
        return False
    seen = Counter()
    for g in raw:
        k = g["oid"]
        if k in labels and sum(g["seg"]["counts"][1::2]) >= MIN_AREA:
            seen[k] += 1
            if seen[k] >= MIN_CANDIDATES:
                return True
    return False


def novel(raw, used):
    """Reproduce the diagnostic dense branch, including its extra 24-site check.

    The caller supplies all actual prior prompts for the frame. The return
    value contains the raw RLE and score; it is for later verification only.
    """
    if not possible(raw, used):
        return []
    ev = _evidence(raw, used)
    oid, area, _, same, _, assoc, _ = ev
    n = len(raw)
    counts = _counts(ev, raw[0]["seg"]["size"])
    votes = (assoc >= SITE_IOU).sum(1)
    out = []
    for label in sorted(counts):
        if counts[label] < MIN_SITES or not (oid[n:] == label).any():
            continue
        ids = np.flatnonzero(oid[:n] == label)
        if len(ids) < MIN_CANDIDATES:
            continue
        best = []
        for j in sorted(ids, key=lambda k: (-votes[k], -area[k], k)):
            if area[j] >= MIN_AREA and not any(same[j, i] >= SITE_IOU for i in best):
                best.append(j)
        if len(best) < MIN_CANDIDATES:
            continue
        for j in best:
            if same[j, n:].max(initial=0.0) < SITE_IOU:
                out.append(dict(raw[j], role="crowded", votes=int(votes[j])))
    return out
