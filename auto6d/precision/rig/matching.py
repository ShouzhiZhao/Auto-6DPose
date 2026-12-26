"""Calibrated one-to-one mask tracks for calibrated cameras.

A track is a proposal for one CAD instance in the reference camera, with at
most one detection per view. A stereo ambiguity can return a second low-prior
pair for one reference mask, never two primary owners. The caller retains unmatched reference masks for
single-view fallback. No scene history, target count or object labels other
than the detector's own CAD proposals are needed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from auto6d.association import Group, _Geometry, _Mask, _duplicate


def _measurement(view, mask, inv):
    """Compute a compact angular descriptor once even for multiple CAD labels."""
    if mask.shape != view.rgb.shape[:2]:
        raise ValueError("Mask shape does not match its camera")
    bitmap = mask.view(np.uint8) if mask.dtype == bool else (mask != 0).view(np.uint8)
    x, y, w, h = cv2.boundingRect(bitmap)
    if w == 0 or h == 0:
        raise ValueError("Empty instance mask")
    region = np.s_[y : y + h, x : x + w]
    crop = bitmap[region]
    m = cv2.moments(crop, binaryImage=True)
    area = int(m["m00"])
    centroid = np.array([m["m10"], m["m01"]]) / area + [x, y]
    box = np.array([x + (w - 1) * 0.5, y + (h - 1) * 0.5])
    uv = np.stack([0.7 * centroid + 0.3 * box, box])
    T = np.asarray(view.view_to_ref, dtype=np.float64)
    directions = np.column_stack([uv, np.ones(2)]) @ inv.T @ T[:3, :3].T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # All extremal pixels lie on an external contour. Feeding every foreground
    # pixel to convexHull on a multi-megapixel part dominates CPU time.
    contours = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hull = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2)
    span = float(pdist(hull @ inv[:2, :2].T).max()) if len(hull) > 1 else 0.0
    span += np.linalg.norm(inv[:2, :2], ord="fro") / np.sqrt(2)
    z = mad = weight = 0.0
    if view.depth is not None:
        obs = view.depth[region][crop != 0]
        obs = obs[(obs > 20) & (obs < 65535) & np.isfinite(obs)]
        if len(obs) >= max(8, 0.01 * area):
            z = float(np.median(obs))
            mad = float(np.median(np.abs(obs - z)))
            weight = min(1.0, len(obs) / (0.25 * area))
    return T, directions, span, z, mad, weight, (x, y, x + w, y + h), crop, area


def _describe(view, det, key, diameter, inv, cache):
    identity = id(det.mask)
    if identity not in cache:
        cache[identity] = _measurement(view, np.asarray(det.mask), inv)
    T, rays, span, z, mad, w, rect, bitmap, area = cache[identity]
    return _Mask(
        key,
        T[:3, 3] / diameter,
        T[:3, 2],
        rays,
        span,
        z / diameter,
        w / (1.0 + (mad / (0.24 * diameter)) ** 2),
        float(np.clip(det.score, 0.0, 1.0)),
        rect,
        bitmap,
        area,
    )


@dataclass
class _Track:
    ids: tuple[int, ...]
    center: np.ndarray
    confidence: float
    priority: float
    value: float


def _pairs(g, left, right):
    """Stereo hypotheses in units of CAD diameter. Reserve both endpoints."""
    a, b = left[:, None], right[None, :]
    u, v = g.ray[a], g.ray[b]
    base = g.origin[b] - g.origin[a]
    dot = (u * v).sum(-1)
    det = np.maximum(1.0 - dot * dot, 0.0)
    ranged = np.maximum(g.depth[a], g.depth[b]) >= 0.35
    weak = (det < 4e-5) | (np.linalg.norm(base, axis=-1) < 1e-5) | (ranged & (det < 0.001))
    du = (base * u).sum(-1)
    dv = (base * v).sum(-1)
    t = (du - dot * dv) / np.where(weak, 1.0, det)
    h = t * dot - dv
    p = 0.5 * (g.origin[a] + g.origin[b] + t[..., None] * u + h[..., None] * v)
    if weak.any():
        obs = np.where(g.depth[a] >= g.depth[b], a, b)
        r = g.ray[obs]
        z = (g.z[obs] + 0.13) / (r * g.axis[obs]).sum(-1)
        p = np.where(weak[..., None], g.origin[obs] + z[..., None] * r, p)
    # A high detection score cannot make a geometrically bad link plausible.
    qa, qb = g.evidence(p, a), g.evidence(p, b)
    score = np.sqrt(qa * qb)
    score[weak & ~ranged] = 0
    # Occlusion changes visible size. Keep this a soft penalty and relax it
    # further for different viewing directions.
    za = ((p - g.origin[a]) * g.axis[a]).sum(-1)
    zb = ((p - g.origin[b]) * g.axis[b]).sum(-1)
    ratio = np.maximum(0.01, za * g.span[a]) / np.maximum(0.01, zb * g.span[b])
    score *= 1 / (1 + 0.35 * (dot.clip(0, 1) * np.log(ratio)) ** 2)
    chosen = np.zeros(score.shape, bool)
    for values, mask in ((score, chosen), (score.T, chosen.T)):
        top = np.argsort(-values, axis=1, kind="stable")[:, :4]
        np.put_along_axis(mask, top, True, axis=1)
    ii, jj = np.nonzero(chosen & (score >= 0.12))
    return ii, jj, p[ii, jj], score[ii, jj]


def _seeds(g, cameras):
    """Two-way assignment on every pair, including pairs without camera 0.

    Additional cameras vote for triangulated locations before assignment. A
    chain of pair matches alone never authorizes a merged track.
    """
    selected = set()
    seeds = set()
    for a, b in combinations(cameras, 2):
        l, r = cameras[a], cameras[b]
        i, j, center, weight = _pairs(g, l, r)
        if not len(i):
            continue
        ids = np.column_stack((l[i], r[j]))
        support = np.zeros(len(i))
        for k, pool in cameras.items():
            if k in (a, b):
                continue
            ev = g.evidence(center[:, None], pool[None, :])
            # Prefer the best geometry rather than the most confident alias.
            ev /= (0.28 + 0.72 * g.score[pool]) ** 0.60
            which = ev.argmax(1)
            best = ev[np.arange(len(i)), which]
            support += np.clip((best - 0.34) / 0.60, 0.0, 1.0)
            ids = np.column_stack((ids, np.where(best > 0.40, pool[which], -1)))
        # Invalid edges have zero value. Leaving a mask unassigned carries no
        # penalty, so implausible pairings need not displace good ones.
        table = np.zeros((len(l), len(r)))
        table[i, j] = np.maximum(weight - 0.13, 0.0) * (1 + 0.40 * np.minimum(2.0, support))
        rows, cols = linear_sum_assignment(table, maximize=True)
        selected.update((int(l[x]), int(r[y])) for x, y in zip(rows, cols) if table[x, y] > 0.0)
        for link in ids.tolist():
            seeds.add(tuple(link[:2]))
            link = tuple(sorted(t for t in link if t >= 0))
            if len(link) > 2:
                seeds.add(link)
    return selected, seeds


def _fit(g, ids):
    """Batch least squares in reference coordinates with per-view visibility checks."""
    o, P = g.origin[ids], g.projector[ids]
    H = P.sum(1)
    b = (P @ o[..., None]).sum(1)[..., 0]
    parallax = np.linalg.eigvalsh(H)[:, 0] / ids.shape[1]
    flat = np.linalg.norm(o - o[:, 0:1], axis=-1).max(1) < 1e-5
    weak = (parallax < 2.5e-4) | flat
    has_z = g.depth[ids].max(1) >= 0.35
    invalid = ((parallax < 1e-5) | flat) & ~has_z
    if (weak & has_z).any():
        w = g.depth[ids] * (weak & has_z)[:, None]
        A = g.axis[ids]
        z = g.z[ids] + 0.13 + (o * A).sum(-1)
        H += (A.transpose(0, 2, 1) * w[:, None]) @ A
        b += (A * (w * z)[..., None]).sum(1)
    H[invalid] = np.eye(3)
    p = np.linalg.solve(H, b[..., None])[..., 0]
    ev = g.evidence(p[:, None], ids)
    # Dispersion is strongest evidence of a splice in a crowded ray bundle.
    geom = ev / (0.28 + 0.72 * g.score[ids])
    ok = (~invalid) & (geom.min(1) > 0.19) & (geom.mean(1) > 0.41)
    conf = (0.75 * ev.mean(1) + 0.25 * ev.min(1)) * (1 - 0.26 / ids.shape[1])
    conf[~ok] = 0.0
    return p, conf


def _tracks(g, cameras, ref):
    selected, seeds = _seeds(g, cameras)
    sizes = defaultdict(list)
    for link in sorted(seeds):
        sizes[len(link)].append(link)
    for n, links in sizes.items():
        ids = np.array(links)
        centers, score = _fit(g, ids)
        for i in np.flatnonzero(score > 0.105):
            link = links[i]
            q = float(score[i])
            anchored = link[0] in ref
            # Independent pair assignments provide cycle evidence. The reward
            # for using several cameras saturates to avoid attaching outliers.
            ratio = sum(edge in selected for edge in combinations(link, 2)) * 2 / (n * (n - 1))
            merit = q * (0.78 + 0.22 * ratio)
            rank = merit * (1 + 0.30 * min(n - 2, 2)) * (1.15 if anchored else 1.0)
            utility = merit * (n - 1 + 0.4 * anchored)
            yield _Track(link, centers[i], q, rank, utility)


def _pack(candidates):
    """Disjoint multi-camera tracks, with local exchanges to recover lost sites."""
    ordered = sorted(candidates, key=lambda h: (-h.priority, h.ids))
    owners = {}

    def occupy(track):
        for k in track.ids:
            owners[k] = track

    for h in ordered:
        if all(k not in owners for k in h.ids):
            occupy(h)
    # Consider replacing a single conflicting track by two disjoint ones.
    # Only tracks touching exactly one owner qualify, keeping the neighborhood
    # small. This fixes the common crossing in which one link consumes the only
    # available partner of a second physical anchor.
    for _ in range(2):
        rivals = defaultdict(list)
        for h in ordered:
            shared = {owners[k].ids for k in h.ids if k in owners}
            if len(shared) == 1 and h.ids not in shared:
                rivals[next(iter(shared))].append(h)
        changed = False
        for key in sorted(rivals):
            owner = owners.get(key[0])
            if owner is None or owner.ids != key:
                continue
            pool = [h for h in rivals[key] if all(k not in owners or owners[k] is owner for k in h.ids)]
            best = owner.value
            choice = None
            for i, h in enumerate(pool):
                if h.value > best:
                    best, choice = h.value, (h,)
                for alt in pool[i + 1 :]:
                    if h.value + alt.value > best and not set(h.ids).intersection(alt.ids):
                        best, choice = h.value + alt.value, (h, alt)
            if choice:
                for k in owner.ids:
                    del owners[k]
                for h in choice:
                    occupy(h)
                changed = True
        if not changed:
            break
    return [h for h in ordered if owners.get(h.ids[0]) is h]


def _ambiguous(kept, candidates, unique):
    """Reserve a few alternate depth layers for unverified reference pairs.

    A three-view track or a measured depth prevents this retry. The other
    mask must be unused, in the same supporting camera, and supply almost
    equal evidence for a distinct point on the reference ray.
    """
    occupied = {i for h in kept for i in h.ids}
    leaders = {h.ids[0]: h for h in kept if len(h.ids) == 2 and unique[h.ids[0]].key[0] == 0}
    if not leaders:
        return []
    limit = max(1, len(leaders) // 8)
    extra = []
    for h in sorted(candidates, key=lambda h: (-h.confidence, h.ids)):
        if len(h.ids) != 2:
            continue
        i, j = h.ids
        parent = leaders.get(i)
        if not parent or j in occupied or h.confidence < 0.80 * parent.confidence:
            continue
        a = parent.ids[1]
        if unique[a].key[0] != unique[j].key[0] or max(unique[k].weight for k in (i, j, a)) >= 0.35:
            continue
        if np.linalg.norm(h.center - parent.center) < 0.18:
            continue
        if any(np.linalg.norm(m.center - h.center) < 0.15 for m in kept):
            continue
        leaders.pop(i)
        occupied.add(j)
        extra.append(_Track(h.ids, h.center, 0.5 * min(h.confidence, parent.confidence), 0.0, 0.0))
        if len(extra) >= limit:
            break
    return extra


def _automatic(oid, masks, diameter):
    cameras = defaultdict(list)
    unique = []
    # Canonical order by observed location rather than detection arrival order.
    for m in sorted(masks, key=lambda x: (x.key[0], -x.confidence, x.rect, x.area)):
        rows = cameras[m.key[0]]
        if not any(_duplicate(m, unique[i]) for i in rows):
            rows.append(len(unique))
            unique.append(m)
    if len(cameras) < 2:
        return []
    cameras = {k: np.array(v) for k, v in sorted(cameras.items())}
    refs = set(cameras.get(0, ()))
    data = {}
    for mode in (0, 1):
        g = _Geometry(unique, mode)
        for tr in _tracks(g, cameras, refs):
            if tr.ids not in data or tr.priority > data[tr.ids].priority:
                data[tr.ids] = tr
    if len(cameras) == 2:
        l, r = cameras.values()
        table = np.zeros((len(l), len(r)))
        for (i, j), t in data.items():
            table[i - l[0], j - r[0]] = t.value
        x, y = linear_sum_assignment(table, maximize=True)
        kept = [data[(l[i], r[j])] for i, j in zip(x, y) if table[i, j] > 0]
    else:
        kept = _pack(data.values())
    kept += _ambiguous(kept, data.values(), unique)
    return [
        Group(oid, tuple(unique[i].key for i in h.ids), h.confidence, h.center * diameter) for h in kept
    ]


def associate(views, diameters):
    """Return calibrated proposals in descending confidence order.

    Depth is optional per view. External IDs only constrain matching to a common
    CAD. Every center is expressed in millimetres in the first camera frame.
    """
    if not 1 <= len(views) <= 8:
        raise ValueError("Expected one to eight views")
    tagged = defaultdict(list)
    detections = defaultdict(list)
    for i, v in enumerate(views):
        inv = np.linalg.inv(np.asarray(v.K, dtype=np.float64))
        cache = {}
        for j, d in enumerate(v.detections):
            diameter = diameters.get(d.oid)
            if diameter is None or not np.isfinite(diameter) or diameter <= 0:
                raise ValueError("Expected positive diameters")
            m = _describe(v, d, (i, j), diameter, inv, cache)
            if d.instance is None:
                detections[d.oid].append(m)
            else:
                group = tagged[d.instance]
                if group and (group[0][0] != d.oid or group[-1][1].key[0] == i):
                    raise ValueError("Conflicting CAD or repeated camera")
                group.append((d.oid, m))
    out = []
    for group in tagged.values():
        if len(group) < 2:
            continue
        oid = group[0][0]
        masks = [r[1] for r in group]
        fits = [_Geometry(masks, m).fit(range(len(masks))) for m in (0, 1)]
        best = max((v for v in fits if v is not None), key=lambda v: v[1], default=None)
        if best is None:
            raise ValueError("Inconsistent explicit instance geometry")
        p, q = best
        out.append(Group(oid, tuple(m.key for m in masks), q, p * diameters[oid]))
    if len(views) > 1:
        for oid, items in detections.items():
            out.extend(_automatic(oid, items, diameters[oid]))
    return sorted(out, key=lambda g: (-g.prior, g.indices))
