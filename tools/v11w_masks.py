"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import time
import math
import numpy as np

NAMES = ("spot", "sam6d", "cnos")


SOURCE_LIMIT = 40


CLUSTERS = 32


LIMIT = 48


MIN_CLUSTERS = 6


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _adapt(row, name):
    scene, image, oid = (row[k] for k in ("scene_id", "image_id", "category_id"))
    score = float(row["score"])
    require(
        all(isinstance(a, int) and a >= 0 for a in (scene, image, oid))
        and oid >= 0
        and math.isfinite(score)
        and score >= 0,
        "Invalid public prediction",
    )
    seg = row["segmentation"]
    h, w = seg["size"]
    counts = seg["counts"]
    require(
        isinstance(counts, list)
        and h > 0
        and w > 0
        and sum(counts) == h * w
        and min(counts) >= 0,
        "Invalid RLE mask",
    )
    if not sum(counts[1::2]):
        return None
    return dict(
        scene=scene,
        image=image,
        oid=oid,
        score=score,
        src=name,
        seg=dict(size=[h, w], counts=counts),
    )


def _seconds(values):
    times = {float(x["time"]) for x in values}
    require(len(times) == 1, "Missing or inconsistent frame timing")
    seconds = times.pop()
    require(math.isfinite(seconds) and seconds >= 0, "Invalid external detector time")
    return seconds


def _normalize(values):
    """Combine within-source score ratio and tie-aware position in this frame."""
    x = np.asarray(values, dtype=np.float64)
    hi = x.max(initial=0)
    if hi <= 0:
        return np.zeros_like(x)
    order = np.sort(x)
    above = len(x) - np.searchsorted(order, x, side="right")
    return (x / hi) * np.sqrt(1 - above / len(x))


def _proposals(group):
    from pycocotools import mask as coco

    if not group:
        return []
    h, w = group[0]["seg"]["size"]
    require(
        all(q["seg"]["size"] == [h, w] for q in group),
        "Detector frame dimension mismatch",
    )
    rle = coco.frPyObjects([q["seg"] for q in group], h, w)
    overlap = coco.iou(rle, rle, [0] * len(group))
    source = np.asarray([q["src"] for q in group])
    ids = np.asarray([q["oid"] for q in group])
    raw = np.asarray([q["score"] for q in group])
    norm = np.zeros(len(group))
    same = overlap * (ids[:, None] == ids[None, :])
    agreement = np.zeros_like(norm)
    site = np.zeros_like(norm)
    for name in NAMES:
        use = source == name
        if not use.any():
            continue
        norm[use] = _normalize(raw[use])
        agreement += same[:, use].max(1) / len(NAMES)
        site += overlap[:, use].max(1) / len(NAMES)
    prior = (0.22 + 0.78 * norm) * (0.4 + 0.6 * agreement) * (0.5 + 0.5 * site)
    items = [
        dict(q, norm=float(n), agreement=float(a), site=float(s), prior=float(p))
        for q, n, a, s, p in zip(group, norm, agreement, site, prior, strict=True)
    ]
    order = np.argsort(-prior, kind="stable")
    live = np.ones(len(items), bool)
    clusters = []
    for i in order:
        if not live[i]:
            continue
        active = live & (same[i] > 0.5)
        live[active] = False
        keep = [items[i]]
        available = active & (source != source[i]) & (overlap[i] < 0.995)
        if available.any():
            j = next(idx for idx in order if available[idx])
            if prior[j] >= 0.4 * prior[i]:
                keep.append(items[j])
        clusters.append(keep)
        if len(clusters) >= CLUSTERS:
            break
    return clusters


def _select(clusters):
    if not clusters:
        return []
    # Relax the cutoff continuously in frames with many corroborated masks.
    strong = sum(g[0]["agreement"] >= 0.53 and g[0]["norm"] > 0.37 for g in clusters)
    relative = 0.435 - 0.145 * min(1, max(0, (strong - 12) / 8))
    count = sum(g[0]["prior"] >= relative * clusters[0][0]["prior"] for g in clusters)
    n = min(CLUSTERS, len(clusters), max(MIN_CLUSTERS, count))
    spare = LIMIT - n
    result = []
    for cluster, g in enumerate(clusters[:n]):
        result.append(dict(g[0], cluster=cluster))
        if spare and len(g) > 1:
            result.append(dict(g[1], cluster=cluster))
            spare -= 1
    return result


def frame(streams):
    """Process a single frame, including all detector times before filtering."""
    require(set(streams) == set(NAMES), "Expected exactly three sources")
    external = {name: _seconds(streams[name]) for name in NAMES}
    begin = time.perf_counter()
    group = []
    for name in NAMES:
        values = [_adapt(r, name) for r in streams[name]]
        live = [m for m in values if m is not None]
        group.extend(sorted(live, key=lambda m: -m["score"])[:SOURCE_LIMIT])
    require(len({(r["scene"], r["image"]) for r in group}) == 1, "Empty or mixed frame")
    chosen = _select(_proposals(group))
    elapsed = time.perf_counter() - begin
    return chosen, dict(
        sources=external, external=math.fsum(external.values()), selection=elapsed
    )
