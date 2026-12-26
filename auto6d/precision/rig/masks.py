"""Common mask geometry and distinct-site selection."""

import cv2
import numpy as np


def roi(mask):
    l, t, w, h = cv2.boundingRect(mask.view("u1"))
    return (l, t, l + w, t + h)


def pair_iou(x, y):
    a, b = x[:2]
    c, d = y[:2]
    l, t = max(a[0], c[0]), max(a[1], c[1])
    r, h = min(a[2], c[2]), min(a[3], c[3])
    if l >= r or t >= h:
        return 0.0
    z = np.count_nonzero(
        b[t - a[1] : h - a[1], l - a[0] : r - a[0]] & d[t - c[1] : h - c[1], l - c[0] : r - c[0]]
    )
    return z / max(1, x[2] + y[2] - z)


def patches(v):
    result = []
    for d in v.detections:
        box = roi(d.mask)
        l, t, r, b = box
        m = d.mask[t:b, l:r]
        result.append((box, m, int(np.count_nonzero(m))))
    return result


def spread(view, order):
    """Do not let alternate CAD labels of one region crowd out other instances."""
    blocks = patches(view)
    kept = []
    alternates = []
    for k in order:
        if any(pair_iou(blocks[k], blocks[h]) > 0.62 for h in kept):
            alternates.append(k)
        else:
            kept.append(k)
    return kept, alternates
