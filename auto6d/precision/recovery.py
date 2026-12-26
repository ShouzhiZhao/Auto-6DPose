"""Verified CAD reassignment for localization after a detection table is sealed.

Only pose estimates, observations, nominal models and a requested inventory enter
this module. No benchmark ID, detector setting or validation labels are inputs.
"""

from collections import Counter, defaultdict
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from pycocotools import mask as coco
from tools.validation import require as check
from tools import mask_selection
from tools.surface_roles import _local

CAP = 6
LIMIT = 3
STRONG = 0.15
ADEQUATE = 0.075
MATCH = 0.30


def depth_samples(seg, depth):
    # Sample within the exact detector RLE, with uniform spacing by foreground area.
    lengths = np.asarray(seg["counts"], np.int64)
    ends = np.cumsum(lengths)
    starts = ends[: (len(ends) // 2) * 2 : 2]
    runs = lengths[1::2]
    cdf = np.cumsum(runs)
    n = int(cdf[-1])
    k = min(160, n)
    ranks = ((np.arange(k) + 0.5) * n / k).astype(int)
    ids = np.searchsorted(cdf, ranks, side="right")
    pos = starts[ids] + ranks - (cdf[ids] - runs[ids])
    vals = depth[pos % depth.shape[0], pos // depth.shape[0]]
    vals = vals[(vals > 20) & np.isfinite(vals)]
    if len(vals) < max(8, 0.20 * k):
        return 0.0, 0.0
    z = float(np.median(vals))
    return z, float(np.median(abs(vals - z)))


def proposal_pool(streams, color):
    """Keep masks compressed until a genuine second network request is needed."""
    by_source = {}
    for key, group in streams.items():
        rows = []
        for r in group:
            seg = r["segmentation"]
            runs = seg["counts"]
            if not sum(runs[1::2]):
                continue
            if any(c == 0 for c in runs[1:]):
                from tools.inference_pipeline import _rle, _mask

                seg = _rle(_mask(seg))
            rows.append(dict(oid=int(r["category_id"]), score=float(r["score"]), seg=seg, src=key))
        if rows:
            by_source[key] = rows
    if color and len(by_source) > 1:
        # Same primary stream, corroboration and ordering as prompts(view).
        groups = list(by_source)
        first = []
        combined = []
        for key, rows in by_source.items():
            rows.sort(key=lambda x: -x["score"])
            if key == groups[0]:
                first = rows
            combined.extend(rows[: mask_selection.SOURCE_LIMIT])
        propose = _local(mask_selection._proposals, NAMES=tuple(groups))
        extra = mask_selection._select(propose(combined))
        rows = {(q["src"], q["oid"], tuple(q["seg"]["counts"])): q for q in first + extra}.values()
    else:
        rows = [q for group in by_source.values() for q in group]
    bank = {}
    for row in rows:
        seg = row["seg"]
        oid = row["oid"]
        key = (oid, tuple(seg["counts"]))
        score = float(row.get("prior", row["score"]))
        check(math.isfinite(score) and score >= 0, "Invalid detector score")
        if key not in bank or score > bank[key]["score"]:
            bank[key] = dict(category_id=oid, score=score, segmentation=seg)
    return list(bank.values())


class Evidence:
    """Shared compressed geometry for all comparisons at a single image."""

    def __init__(self, pool, K, depth):
        self.pool = pool
        if not pool:
            return
        shape = pool[0]["segmentation"]["size"]
        check(depth is None or tuple(depth.shape) == tuple(shape), "Unaligned depth")
        K = np.asarray(K, dtype=np.float32).reshape(3, 3)
        masks = coco.frPyObjects([m["segmentation"] for m in pool], *shape)
        # Some pycocotools builds use a byte counter in their batch area API.
        # The sum of the foreground runs is exact for any size of proposal list.
        boxes = np.concatenate(
            [coco.toBbox(masks[j : j + 128]) for j in range(0, len(masks), 128)]
        ).astype(float)
        areas = np.asarray([sum(q["segmentation"]["counts"][1::2]) for q in pool], float)
        w, h = boxes[:, 2], boxes[:, 3]
        fx, fy = K[0, 0], K[1, 1]
        check((areas > 0).all() and min(fx, fy) > 0, "Invalid camera or mask")
        ranges = np.zeros((len(pool), 2))
        if depth is not None:
            ranges[:] = [depth_samples(q["segmentation"], depth) for q in pool]
        self.features = dict(
            original=list(enumerate(pool)),
            labels=np.array([q["category_id"] for q in pool]),
            scores=np.array([q["score"] for q in pool]),
            centers=(boxes[:, :2] + 0.5 * (boxes[:, 2:] - 1) - K[:2, 2]) / [fx, fy],
            spans=np.hypot(w / fx, h / fy),
            aspect=np.minimum(w, h) / np.maximum(w, h),
            areas=areas,
            overlap=coco.iou(masks, masks, [0] * len(pool)),
            ranges=ranges,
            fill=areas / (w * h),
        )


def catalog(metadata):
    out = {}
    for oid, v in metadata.items():
        sizes = np.sort([v["size_" + a] for a in "xyz"])
        center = np.array([v["min_" + a] + 0.5 * v["size_" + a] for a in "xyz"])
        out[int(oid)] = (center, float(v["diameter"]), sizes / sizes[-1])
    return out


def reliable(requests, rows, catalog, f):
    """Top-N proposals supported by a same-label original mask. Never modify any pose."""
    matches = []
    frozen = defaultdict(list)
    spots = Counter()
    zlist = []
    for obj, n in requests.items():
        center, d, _ = catalog[obj]
        eligible = np.flatnonzero(f["labels"] == obj)
        ranked = sorted(rows.get(obj, []), key=lambda x: -x[0])[:n]
        spots[obj] = len(ranked)
        if not eligible.size:
            continue
        for rank, (score, R, t) in enumerate(ranked):
            p = R @ center + t
            if score < ADEQUATE or p[2] <= 0:
                continue
            uv = p[:2] / p[2]
            r = np.linalg.norm(f["centers"][eligible] - uv, axis=1) * p[2] / d
            scale = f["spans"][eligible] * p[2] / d
            z = f["ranges"][eligible, 0]
            sensor = np.where(z > 0, np.abs(z - p[2] + 0.16 * d) / d, 0)
            geometry = np.exp(
                -0.5
                * (
                    (r / 0.205) ** 2
                    + (np.log(np.maximum(0.01, scale) / 0.86) / 0.46) ** 2
                    + (sensor / 0.30) ** 2
                )
            )
            j = int(np.argmax(geometry))
            if score < STRONG and geometry[j] < MATCH:
                continue
            matches.append(
                (float(score), float(geometry[j]), obj, rank, int(eligible[j]), float(p[2]))
            )
    forbidden = np.zeros(len(f["labels"]), bool)
    for score, fit, o, rank, j, z in sorted(matches, reverse=True):
        if forbidden[j]:
            continue
        if fit < 0.06:
            # Uncertain geometric attribution must not suppress an unrelated official mask.
            # Preserve the strong output itself even when its mask cannot be identified.
            frozen[o].append(rank)
            continue
        forbidden |= f["overlap"][j] > 0.48
        frozen[o].append(rank)
        zlist.append(z)
    return spots, frozen, forbidden, float(np.median(zlist)) if zlist else 0.0


def candidates(requests, catalog, f, locked, zref):
    labels = f["labels"]
    q = f["scores"]
    overlaps = f["overlap"]
    area = f["areas"]
    order = np.argsort(-q, kind="stable")
    sites = []
    for j in order:
        if locked[j] or area[j] < 36 or f["fill"][j] < 0.065:
            continue
        if any(overlaps[j, k] > 0.55 for k in sites):
            continue
        sites.append(int(j))
    if not sites:
        return [], {}
    idx = np.array(sites)
    z, mad = f["ranges"][idx].T
    zproxy = np.where(z > 0, z, zref)
    strength = np.sqrt(q[idx] / max(1.0e-8, q.max()))
    rank_bonus = np.array([0.075 if int(o) not in requests else 0.0 for o in labels[idx]])
    output = {}
    for o in requests:
        _, diameter, aspect = catalog[o]
        scale = f["spans"][idx] * zproxy / diameter
        # Calibrated masks and same-frame range. A missing sensor never becomes a pseudo depth map.
        sigma = np.where(z > 0, 0.37, 0.58)
        scale_term = np.where(
            zproxy > 0, np.exp(-0.5 * (np.log(scale.clip(0.02) / 0.90) / sigma) ** 2), 0.64
        )
        roughness = np.exp(-0.5 * (mad / (0.32 * diameter)) ** 2)
        shape = np.exp(-0.5 * (np.maximum(0, 0.62 * aspect[0] - f["aspect"][idx]) / 0.24) ** 2)
        fill = np.clip(f["fill"][idx] / 0.45, 0.1, 1)
        value = (
            0.32 * strength
            + 0.25 * scale_term
            + 0.14 * shape
            + 0.13 * roughness
            + 0.09 * fill
            + rank_bonus
        )
        impossible = (z > 0) & ((scale > 1.75) | (scale < 0.18) | (mad > 0.58 * diameter))
        already = labels[idx] == o
        if np.any(labels == o):
            already |= overlaps[idx][:, labels == o].max(axis=1) > 0.80
        value[impossible | already | (value < 0.53)] = 0
        output[o] = value
    return sites, output


def pick(requests, rows, catalog, f):
    count, locked, explained, zref = reliable(requests, rows, catalog, f)
    # If every class is full and has a trusted pose, no replacement could
    # pass the class lock. Avoid the quadratic search over leftover masks.
    if all(count[o] == n and locked[o] for o, n in requests.items()):
        return [], dict(locked), Counter(skipped=1)
    sites, values = candidates(requests, catalog, f, explained, zref)
    slots = []
    coverage = Counter()
    missing = Counter()
    for obj, n in sorted(requests.items()):
        missing[obj] = n - count[obj]
        weak = n - len(locked[obj])
        coverage["requested"] += n
        coverage["protected"] += len(locked[obj])
        coverage["open"] += weak
        coverage["short"] += missing[obj]
        coverage["weak"] += weak - missing[obj]
        if weak:
            # Allocate real count deficits first, then alternate CAD claims for weak positions.
            for j in range(min(weak, LIMIT)):
                slots.append((obj, "short" if j < missing[obj] else "weak", j))
    attempts = []
    if sites and slots:
        # One primary assignment per original mask site. Each CAD retains at most three attempts.
        jobs = np.stack(
            [
                values[o] + (2.0 if kind == "short" else 1.0) * (values[o] > 0)
                for o, kind, _ in slots
            ]
        )
        ii, jj = linear_sum_assignment(jobs, maximize=True)
        pairs = sorted(zip(ii, jj), key=lambda p: -jobs[p])
        for a, b in pairs:
            if jobs[a, b] <= 0 or len(attempts) >= CAP:
                continue
            o, kind, ordinal = slots[a]
            j = sites[b]
            rawindex, record = f["original"][j]
            check(record["category_id"] != o and not explained[j], "Invalid reassignment")
            attempts.append(
                dict(
                    target=o,
                    reason=kind,
                    slot=ordinal,
                    mask_index=j,
                    source_row=rawindex,
                    source_cad=record["category_id"],
                    priority=float(values[o][b]),
                )
            )
            coverage[kind + "_attempts"] += 1
    coverage["requests"] += len(attempts)
    coverage["masks"] += len(f["labels"])
    coverage["frames"] += 1
    coverage["with_requests"] += int(bool(attempts))
    coverage["with_shortfall"] += int(any(missing.values()))
    coverage["with_weak"] += int(coverage["weak"] > 0)
    coverage["num_sites"] += len(sites)
    return attempts, dict(locked), coverage


def alternatives(candidates, task):
    by = defaultdict(list)
    for p in candidates:
        ((cam, i),) = p["evidence"]["indices"]
        item = task["attempts"][i]
        check(cam == 0 and item["target"] == p["obj_id"], "Reassigned a different CAD")
        support = float(p["evidence"]["support"][0])
        surf = p["evidence"].get("surface", {})
        live = surf.get("live", 0) > 0.40
        evidence = surf.get("evidence", 0.0) if live else 0.0
        q = float(p["score"])
        check(np.isfinite(q) and q >= 0, "Invalid output")
        # A fill cannot displace a baseline result.
        if q <= 0 or support < 0.24:
            continue
        weight = (0.45 + 0.55 * item["priority"]) * (0.6 + 0.4 * min(1.0, support / 0.65))
        rank = q * weight * math.exp(0.6 * min(0.35, evidence))
        valid = support >= 0.45 and (not live or evidence >= -0.15)
        by[p["obj_id"]].append((rank, valid, np.reshape(p["R"], (3, 3)), np.asarray(p["t"])))
    return by


def plan(needs, old, cat, evidence):
    """Bind protection to the selected slots, using original Detection scores."""
    if not evidence.pool:
        return [], [], 0
    requests, locked, _ = pick(
        needs, {o: [p[:3] for p in rows] for o, rows in old.items()}, cat, evidence.features
    )
    trusted = sorted(o for o, ids in locked.items() if ids)
    # Filter after assignment to avoid reallocating an existing mask site.
    selected = [
        q
        for q in requests
        if q["target"] not in trusted or len(old.get(q["target"], [])) < needs[q["target"]]
    ]
    for q in selected:
        r = evidence.pool[q["mask_index"]]
        q.update(seg=r["segmentation"], score=float(r["score"]))
    return selected, trusted, len(requests)


def select(needs, old, attempts, candidates, cat):
    """All exported slots are immutable. Only append within the requested inventory."""
    slots = {o: list(old.get(o, [])) for o in sorted(needs)}
    verified = alternatives(candidates, dict(attempts=attempts))
    offers = [
        (q, o, R, t) for o, bank in verified.items() for q, ok, R, t in bank if ok and q >= 0.018
    ]
    changes = []
    for q, o, R, t in sorted(offers, key=lambda x: -x[0]):
        if len(slots[o]) >= needs[o]:
            continue
        center = R @ cat[o][0] + t
        if any(
            np.linalg.norm(center - (pose[1] @ cat[label][0] + pose[2]))
            < (0.17 if label == o else 0.10) * min(cat[label][1], cat[o][1])
            for label, bank in slots.items()
            for pose in bank
        ):
            continue
        candidate = (q, R, t, (" ".join(map(str, R.ravel())), " ".join(map(str, t))))
        changes.append(("add", o, len(slots[o])))
        slots[o].append(candidate)
    for o, bank in slots.items():
        before = old.get(o, [])
        check(len(before) <= len(bank) <= needs[o], "Invalid slot count")
        check(all(x is y for x, y in zip(before, bank)), "Existing pose changed")
    return slots, changes, len(offers)


def verify(engine, view, models, attempts):
    """Only issue the new mask/CAD requests. All masks are genuine input masks."""
    from auto6d import Detection, Observation
    from dataclasses import replace
    from tools.inference_pipeline import _mask

    if not attempts:
        return []
    if view.depth is None:
        check(engine._rgb_weights is not None, "RGB verification requires DA3METRIC-LARGE")
    masks = [
        Detection(a["target"], _mask(a["seg"]).astype(bool), a["score"], "provided", str(j))
        for j, a in enumerate(attempts)
    ]
    local = replace(view, detections=masks, clock={}, view_to_ref=np.eye(4))
    obs = Observation([local], models)
    return engine._solve_masks(obs, crop_size=384)["poses"]


def verifier(engine, rgb_weights=None, metric=None):
    """Share frozen parameters and the CAD cache without changing Detection state."""
    from copy import copy

    local = copy(engine)
    local._rgb_weights = rgb_weights
    local._rgb = None
    if rgb_weights is not None and metric is not None:
        from auto6d.rgb import ImageRefinement

        local._rgb = ImageRefinement(metric, engine.device)
    return local
