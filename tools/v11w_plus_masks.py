"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
from collections import Counter
import math
from itertools import groupby
import time
import numpy as np
from . import v11w_masks as base
from .v11w_masks import require

EXTRA = ("muse", "nids")


NAMES = base.NAMES + EXTRA


LIMIT = 80


EXTRA_LIMIT = 32


def _key(r):
    return (r["src"], r["oid"], r["score"], tuple(r["seg"]["counts"]))


def allowance(previous):
    """Repeated corroborated classes increase the frame's search budget."""
    leaders = [next(g) for _, g in groupby(previous, lambda x: x["cluster"])]
    strong = [r["oid"] for r in leaders if r["agreement"] >= 0.71 and r["norm"] >= 0.5]
    repeats = len(strong) - len(set(strong))
    budget = 3 + round(
        0.45 * len(strong) + 2.4 * repeats + 0.4 * max(0, len(leaders) - 18)
    )
    return min(EXTRA_LIMIT, LIMIT - len(previous), budget)


def choose(group, previous):
    from pycocotools import mask as coco

    require(
        previous
        and 0 < len(previous) <= base.LIMIT
        and {g["src"] for g in group} == set(NAMES),
        "Invalid masks",
    )
    h, w = group[0]["seg"]["size"]
    require(
        all(m["seg"]["size"] == [h, w] for m in group), "Mask dimension disagreement"
    )
    records = coco.frPyObjects([m["seg"] for m in group], h, w)
    matrix = coco.iou(records, records, [0] * len(records))
    area = coco.area(records).astype(np.float64)
    oid = np.asarray([m["oid"] for m in group])
    src = np.asarray([m["src"] for m in group])
    same = matrix * (oid[:, None] == oid[None])
    raw = np.asarray([m["score"] for m in group])
    norm = np.zeros(len(group))
    agreement = np.zeros(len(group))
    site = np.zeros(len(group))
    for n in NAMES:
        selected = src == n
        norm[selected] = base._normalize(raw[selected])
        agreement += same[:, selected].max(1) / len(NAMES)
        site += matrix[:, selected].max(1) / len(NAMES)
    prior = (0.22 + 0.78 * norm) * (0.4 + 0.6 * agreement) * (0.5 + 0.5 * site)
    index = {_key(m): i for i, m in enumerate(group)}
    old = [index[_key(m)] for m in previous]

    def extra(i):
        return dict(
            unified_prior=float(prior[i]),
            unified_agreement=float(agreement[i]),
            unified_site=float(site[i]),
        )

    out = [
        dict(m, base_id=m["id"], **extra(i)) for m, i in zip(previous, old, strict=True)
    ]
    peak = same[:, old].max(1)
    spatial = matrix[:, old].max(1)
    # Strong alternative CADs at the same location are eligible. For nested
    # objects a large-mask containment is evidence distinct from mask IoU.
    covered = matrix[:, old] * (area[:, None] + area[old][None]) / (1 + matrix[:, old])
    nested = (
        (covered > area[:, None] * 0.70) & (area[:, None] < 0.45 * area[old][None])
    ).any(1)
    priority = prior * (1 - 0.35 * peak) * (1 + 0.10 * nested + 0.12 * (spatial < 0.5))
    initial = previous[-1]["cluster"] + 1
    maximum = allowance(previous)
    active = (peak < 0.50) & (area >= 64) & (prior >= 0.10)
    chosen = []
    for i in np.argsort(-priority, kind="stable"):
        if not active[i]:
            continue
        row = dict(
            group[i],
            base_id=-1,
            cluster=initial + len(chosen),
            agreement=float(agreement[i]),
            site=float(site[i]),
            norm=float(norm[i]),
            prior=float(prior[i]),
            **extra(i),
        )
        out.append(row)
        active &= same[i] < 0.5
        chosen.append(i)
        if len(chosen) >= maximum:
            break
    counts = Counter(
        dict(
            added=len(chosen),
            previous=len(old),
            budget=maximum,
            nested=int(nested[chosen].sum()),
            small=int((area[chosen] <= 1024).sum()),
            distinct_position=int((spatial[chosen] < 0.50).sum()),
            other_cad_same_position=int((spatial[chosen] >= 0.50).sum()),
            weak_overlap=int((spatial[chosen] < 0.25).sum()),
        )
    )
    counts.update(
        {f"added_{n}": sum(1 for j in chosen if group[j]["src"] == n) for n in NAMES}
    )
    return out, counts


def frame(streams, previous, prior_time):
    require(set(streams) == set(NAMES), "Require five input streams")
    costs = {n: base._seconds(streams[n]) for n in NAMES}
    require(
        math.fsum(costs[x] for x in base.NAMES) == prior_time["external"],
        "Baseline times changed",
    )
    start = time.perf_counter()
    group = []
    for n in NAMES:
        rows = [base._adapt(r, n) for r in streams[n]]
        group.extend(
            sorted((r for r in rows if r is not None), key=lambda m: -m["score"])[
                : base.SOURCE_LIMIT
            ]
        )
    require(
        len({(r["scene"], r["image"]) for r in group + previous}) == 1, "Mixed frames"
    )
    result, counts = choose(group, previous)
    extra = time.perf_counter() - start
    timing = dict(
        sources=costs,
        external=math.fsum(costs.values()),
        base_selection=prior_time["selection"],
        extra_selection=extra,
        selection=prior_time["selection"] + extra,
    )
    return result, counts, timing
