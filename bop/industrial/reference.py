"""Expand reference-camera 2D masks and remove redundant sites."""

import numpy as np
from auto6d import Detection
from tools.validation import require


def overlap(a, b):
    l, t, r, d, m = a
    x, y, w, h, k = b
    u, v = max(l, x), max(t, y)
    U, V = min(r, w), min(d, h)
    if u >= U or v >= V:
        return 0.0
    inter = (m[v - t : V - t, u - l : U - l] & k[v - y : V - y, u - x : U - x]).sum()
    return inter / max(1, m.sum() + k.sum() - inter)


def full(dets, shape):
    result = []
    for oid, q, (l, t, r, b, m), name in dets:
        mask = np.zeros(shape, bool)
        mask[t:b, l:r] = m
        result.append(Detection(int(oid), mask, float(q), name))
    return result


def extra_proposals(anchors, rows, models, shape):
    free = []
    alt = []
    for o, q, box, bits, src in rows:
        require(o in models and src in ("ref-sam", "ref-fastsam"), "Unknown reference proposal")
        l, t, r, b = box
        m = np.unpackbits(bits, count=(b - t) * (r - l)).reshape(b - t, r - l).astype(bool)
        candidate = (o, q, (l, t, r, b, m), src)
        hits = np.asarray([overlap(candidate[2], p[2]) for p in anchors])
        same = np.array([p[0] == o for p in anchors])
        if np.any(same & (hits > 0.44)):
            continue
        score = (
            q
            * (1.0 - 0.43 * hits.max())
            * (1.0 - 0.35 * max([p[1] for j, p in enumerate(anchors) if hits[j] > 0.48] or [0.0]))
        )
        (free if hits.max() < 0.45 else alt).append((score, candidate))
    extra = []
    for group, limit in [(free, 7), (alt, 10)]:
        for weight, item in sorted(group, key=lambda z: -z[0]):
            if len(extra) >= limit:
                break
            if any(overlap(item[2], p[2]) > 0.52 for p in extra):
                continue
            extra.append(item)
    return full(extra, shape)
