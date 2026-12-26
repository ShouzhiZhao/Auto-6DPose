"""Fusion of independent reference detections and auxiliary segmentation masks."""

from collections import Counter, defaultdict
from dataclasses import replace
import math, cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from auto6d import Detection


from auto6d.precision.rig.masks import roi, pair_iou


def patch(box, packed):
    x, y, r, b = box
    m = np.unpackbits(packed, count=(r - x) * (b - y)).reshape(b - y, r - x).view(bool)
    return box, m, int(np.count_nonzero(m))


def det(shape, record, o, s, source):
    (x, y, r, b), m, _ = record
    a = np.zeros(shape, bool)
    a[y:b, x:r] = m
    return Detection(int(o), a, float(np.clip(s, 0.01, 1)), source)


def desc(view, patches):
    coords = []
    shape = []
    for (l, t, r, b), mask, n in patches:
        y = cv2.moments(mask.view("u1"), True)
        c = np.array([l + y["m10"] / max(n, 1), t + y["m01"] / max(n, 1)])
        coords.append(0.7 * c + 0.15 * np.array([l + r - 1, t + b - 1]))
        w = max(1, r - l - 8)
        h = max(1, b - t - 8)
        shape.append(
            [
                math.hypot(w, h) / np.mean([view.K[0, 0], view.K[1, 1]]),
                min(w, h) / max(w, h),
                min(1, n / (w * h)),
            ]
        )
    T = view.view_to_ref
    pix = np.column_stack((np.array(coords), np.ones(len(coords))))
    rays = pix @ np.linalg.inv(view.K).T @ T[:3, :3].T
    return (
        T[:3, 3],
        T[:3, 2],
        rays / np.linalg.norm(rays, axis=1, keepdims=True),
        np.array(shape),
    )


def augment(v, ref, masks, diam):
    if not ref or not masks:
        return []
    p, ids, q = zip(*ref)
    O, Z, a, h = desc(v[0], p)
    C, W, b, g = desc(v[1], masks)
    D = np.asarray([diam[k] for k in ids])[:, None]
    B = C - O
    cos = a @ b.T
    den = 1 - cos * cos
    ta = ((a @ B)[:, None] - cos * (b @ B)[None]) / np.maximum(1e-7, den)
    tb = cos * ta - (b @ B)[None]
    gap = np.linalg.norm(ta[..., None] * a[:, None, :] - B - tb[..., None] * b[None, :, :], axis=-1) / D
    r1 = ta * (a @ Z)[:, None] * h[:, 0, None] / D
    r2 = tb * (b @ W)[None] * g[:, 0] / D
    # Independent proposals stay eligible even under partial occlusion.
    err = (
        (gap / 0.15) ** 2
        + 0.86 * (np.log(r1.clip(0.01) / 0.94) / 0.45) ** 2
        + 0.86 * (np.log(r2.clip(0.01) / 0.94) / 0.45) ** 2
    )
    err += 0.9 * ((h[:, None, 1:] - g[None, :, 1:]) ** 2).sum(2)
    conf = np.exp(-0.5 * err) * (0.6 + 0.4 * np.asarray(q)[:, None])
    conf[(den < 1e-5) | (ta <= 0) | (tb <= 0) | (gap > 0.27) | (np.maximum(r1, r2) > 1.6)] = 0
    result = []
    for obj in dict.fromkeys(ids):
        ix = np.flatnonzero(np.asarray(ids) == obj)
        scores = conf[ix]
        ii, jj = linear_sum_assignment(scores, maximize=True)
        for i, j in zip(ii, jj):
            value = scores[i, j]
            if value >= 0.16:
                result.append((masks[j], obj, min(0.86, 0.26 + 0.56 * value + 0.13 * q[ix[i]])))
    return result


def merge(obs, primary, secondary=(), grids=None):
    """Primary and secondary are packed same-frame masks. Grid keys are view indices."""
    v = obs.views[0]
    shape = v.rgb.shape[:2]
    records = [("ref", primary), ("auxiliary", secondary)]
    by = defaultdict(list, grids or {})
    fused = []
    cells = []
    counts = Counter()
    for tier, rows in records:
        for o, q, box, bits, source in sorted(rows, key=lambda x: -x[1]):
            if o not in obs.models:
                raise ValueError("Reference proposal uses an unknown CAD")
            m = patch(box, bits)
            if m[2] < 20:
                continue
            hit = next(
                (j for j, (b, k, _) in enumerate(fused) if k == o and pair_iou(m, b) > 0.68),
                None,
            )
            if hit is not None:
                old, oid, prior = fused[hit]
                if tier == "auxiliary":
                    fused[hit] = (old, oid, min(1.0, prior + 0.12 * q))
                    counts["confirmed"] += 1
                continue
            if tier == "auxiliary":
                if any(pair_iou(m, b) > 0.65 for b, _, _ in fused) and q < 0.48:
                    continue
                if counts["extra"] >= 12:
                    continue
                q *= 0.78
                counts["extra"] += 1
            else:
                counts["ref"] += 1
            fused.append((m, o, q))
            cells.append(source)
    reference_dets = [det(shape, m, o, q, s) for (m, o, q), s in zip(fused, cells)]
    if not reference_dets:
        reference_dets = list(v.detections)
    newviews = [replace(v, detections=reference_dets)]
    diam = {o: float(info["diameter"]) for o, (_, info) in obs.models.items()}
    for cam, view in enumerate(obs.views[1:], 1):
        seen = defaultdict(list)
        inputs = list(view.detections)
        for d in inputs:
            b = roi(d.mask)
            l, t, r, bm = b
            m = d.mask[t:bm, l:r]
            seen[d.oid].append((b, m, int(np.count_nonzero(m))))
        for p, o, q in sorted(augment((v, view), fused, by[cam], diam), key=lambda item: -item[2]):
            if any(pair_iou(p, b) > 0.66 for b in seen[o]):
                continue
            seen[o].append(p)
            counts["added_views"] += 1
            inputs.append(det(view.rgb.shape[:2], p, o, q, "grid-stereo"))
        newviews.append(replace(view, detections=inputs))
    counts["anchors"] = len(reference_dets)
    return replace(obs, views=newviews), dict(counts)
