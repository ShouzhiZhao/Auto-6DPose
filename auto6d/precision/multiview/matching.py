"""Project live CAD hypotheses to the original 2D proposals and lift orphan masks."""

import numpy as np
from pycocotools import mask as coco
from .surface import raster, project


def visible_masks(bank, x, frames, step):
    # Vertices are in mm. Sampling pixels are (step*x,step*y) of the source image.
    depth = bank.tensor(np.stack([z[::step, ::step] for k, z in frames]))
    v, h, w = depth.shape
    K = bank.tensor(np.stack([k for k, z in frames]))
    K[:, :2] /= step
    active = x["accepted"] | ((x["score"].max(1) > 0.014) & (x["trust"] > 0.34))
    a, b = np.where(
        active[:, None] & (x["values"][:, :, 5] > 0.1) & (x["values"][:, :, 0] > 0.025)
    )
    out = np.zeros((len(a), h, w), np.uint8)
    for oid in np.unique(x["labels"][a]):
        vert, faces, _ = bank.get(int(oid))
        group = np.flatnonzero(x["labels"][a] == oid)
        cap = min(96, max(1, 3600000 // max(len(vert), len(faces))))
        for j in range(0, len(group), cap):
            sub = group[j : j + cap]
            i, f = a[sub], b[sub]
            R, t = bank.tensor(x["R"][i, f]), bank.tensor(x["t"][i, f])
            z = raster(project(vert, R, t, K[f]), faces, max(w, h))[0][:, :h, :w]
            d = depth[f]
            tol = (2.2 + 0.0038 * t[:, 2] + 0.012 * bank.tensor(x["diam"][i])).clamp(
                4, 16
            )[:, None, None]
            out[sub] = ((z > 0) & ((d < 10) | (d + tol >= z))).byte().cpu().numpy()
    return [(a[b == j], out[b == j]) for j in range(v)]


def collapse(rows):
    ids = {}
    same = {}
    masks = []
    sources = {}
    labels = []
    for i, (o, s, p, r) in enumerate(rows):
        k = r["counts"]
        z = ids.get(k)
        if z is None:
            z = len(ids)
            ids[k] = z
            masks.append(i)
        sources[s] = max(p, sources.get(s, 1.0e-8))
        old = same.get((z, s, o))
        if old is None or p > old[0]:
            same[z, s, o] = (p, i)
    for (z, s, o), (p, i) in same.items():
        labels.append((z, o, s, i, (p / sources[s]) ** 0.55))
    return masks, labels


def lift(mask, z, K, cam, step):
    y, x = np.where(mask)
    if len(x) < 18:
        return None
    d = z[y, x]
    ok = d > 10
    if ok.sum() < max(12, len(x) * 0.28):
        return None
    d = d[ok]
    px = np.stack([x[ok] * step, y[ok] * step, np.ones(len(d))])
    points = (np.linalg.solve(K, px) * d).T
    c = np.median(points, axis=0)
    valid = np.linalg.norm(points - c, axis=1)
    q = np.percentile(valid, 65)
    return (c - cam[1]) @ cam[0], q


def correspond(x, frames, cams, bank, proposals):
    step = 3
    projections = visible_masks(bank, x, frames, step)
    labels = x["labels"]
    n, v = x["score"].shape
    same = np.zeros((n, v))
    any_mask = same.copy()
    alternate = same.copy()
    wrong = np.zeros((n, v), int)
    obs = []
    orphans = []
    io_total = 0
    for j, ((K, z), (at, patch), items) in enumerate(
        zip(frames, projections, proposals, strict=True)
    ):
        group = []
        obs.append(group)
        if not items:
            continue
        masks, lines = collapse(items)
        if not masks:
            continue
        src = np.stack([coco.decode(items[k][3])[::step, ::step] for k in masks])
        valid = np.flatnonzero(patch.sum((1, 2)) >= 13)
        a = at[valid]
        patch = patch[valid]
        if len(a):
            pm = bank.tensor(patch).flatten(1)
            mm = bank.tensor(src).flatten(1)
            inter = pm @ mm.T
            iou = (
                (inter / (pm.sum(1, keepdim=True) + mm.sum(1) - inter).clamp_min(1))
                .cpu()
                .numpy()
            )
            best = iou.max(0)
        else:
            iou = np.empty((0, len(masks)))
            best = np.zeros(len(masks))
        io_total += len(items)
        by = [[] for k in masks]
        for k, o, s, i, p in lines:
            by[k].append((o, p, s, i))
        evidence = {}
        # Each source gets at most one vote for a particular CAD at each physical site.
        # These are soft proposals. Spatial ownership is resolved before regrouping.
        for row, b0 in enumerate(a):
            for k in np.flatnonzero((iou[row] >= 0.22) & (iou[row] + 0.13 >= best)):
                ov = float(iou[row, k])
                for o, p, s, i in by[k]:
                    key = (b0, o, s)
                    score = ov * (0.35 + 0.65 * p)
                    if score > evidence.get(key, (0.0,))[0]:
                        evidence[key] = (score, ov, i)
        parts = {}
        for (b0, o, s), (score, ov, i) in evidence.items():
            parts.setdefault((b0, o), []).append((score, ov, i))
        for (b0, o), members in parts.items():
            vals = sorted(members, reverse=True)
            score, ov, i = vals[0]
            strength = 0.78 * score + 0.22 * sum(y[0] for y in vals[:3]) / min(
                3, len(set(t[1] for t in items))
            )
            group.append((int(b0), int(o), i, float(strength), ov))
            any_mask[b0, j] = max(any_mask[b0, j], strength)
            if o == labels[b0]:
                same[b0, j] = strength
            elif strength > alternate[b0, j]:
                alternate[b0, j] = strength
                wrong[b0, j] = o
        if v < 4:
            continue
        # Unexplained pixels can still form a world hypothesis, even without two
        # first-choice single-image 6D estimates. One point per spatial mask.
        strong = (
            (x["accepted"][a])
            & (x["score"][a, j] > 0.048)
            & (x["values"][a, j, 0] > 0.08)
        )
        cover = iou[strong].max(0) if strong.any() else np.zeros(len(masks))
        priority = sorted(
            [
                (max(t[1] for t in by[k]), k)
                for k in np.flatnonzero(cover < 0.46)
                if by[k]
            ],
            reverse=True,
        )
        seen = []
        nz = z[::step, ::step]
        for p, k in priority[:32]:
            if p < 0.32:
                break
            point = lift(src[k], nz, K, cams[j], step)
            if point is None:
                continue
            c, rad = point
            if rad < 4 or any(np.linalg.norm(t - c) < max(7, 0.75 * rad) for t in seen):
                continue
            seen.append(c)
            votes = {}
            for o, q, s, i in by[k]:
                if q > votes.get(o, (0,))[0]:
                    votes[o] = (q, i)
            orphans.append(
                (
                    j,
                    c.tolist(),
                    float(rad),
                    [(int(o), float(q), i) for o, (q, i) in votes.items()],
                )
            )
            if len(seen) >= 12:
                break
    return dict(
        same=same.tolist(),
        any_mask=any_mask.tolist(),
        alternate=alternate.tolist(),
        wrong=wrong.tolist(),
        obs=obs,
        orphans=orphans,
        source_rows=io_total,
    )
