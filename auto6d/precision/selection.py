"""Select spatially distinct poses when an application specifies per-CAD counts."""

from collections import defaultdict
from dataclasses import dataclass
import numpy as np


@dataclass(eq=False)
class Pose:
    oid: int
    score: float
    R: tuple
    t: tuple
    center: np.ndarray
    diameter: float

    @classmethod
    def from_values(cls, oid, score, rotation, translation, info):
        origin = np.array([info["min_" + k] + info["size_" + k] / 2 for k in "xyz"])
        xyz = np.asarray(rotation, dtype=float).reshape(3, 3) @ origin + np.asarray(
            translation, dtype=float
        )
        if not np.isfinite(xyz).all() or xyz[2] <= 0 or not np.isfinite(score) or score < 0:
            raise ValueError("Invalid pose")
        return cls(oid, score, tuple(rotation), tuple(translation), xyz, float(info["diameter"]))


def distinct(records, needs):
    grouped = by_id(records)
    return {o: [grouped[o][j] for j in choices(grouped[o], n)] for o, n in needs.items()}


def choices(rows, n):
    """Sequential soft suppression in CAD-diameter units, identical for every modality and rig."""
    if n == 1 or len(rows) <= n:
        return list(range(min(n, len(rows))))
    c = np.stack([row.center / row.diameter for row in rows])
    z = c[:, 2].clip(0.01)
    ray = c[:, :2] / z[:, None]
    score = np.log(np.maximum([r.score for r in rows], 1e-20))
    occupied = np.zeros(len(rows))
    keep = []
    for t in range(n):
        i = int(np.argmax(score - 4.5 * occupied)) if t else 0
        keep.append(i)
        score[i] = -np.inf
        # Backproject two normalized image centers to a common distance. Projected
        # proximity alone is insufficient to merge parts at different depths.
        xy = (ray - ray[i]) * (2 * z * z[i] / (z + z[i]))[:, None]
        dz = z - z[i]
        duplicate = np.exp(-0.5 * ((xy * xy).sum(1) / (0.115**2) + (dz / 0.24) ** 2))
        occupied = np.maximum(occupied, duplicate)
    return keep


def select_frame(records, needs, competition):
    # Never use CAD labels to choose a dataset-specific threshold.
    subset = [p for p in records if p.oid in needs]
    slots = {o: [] for o in needs}
    if not competition or len(subset) < 2:
        for p in subset:
            if len(slots[p.oid]) < needs[p.oid]:
                slots[p.oid].append(p)
        return slots
    center = np.stack([p.center for p in subset])
    z = center[:, 2]
    ray = center[:, :2] / z[:, None]
    dia = np.array([p.diameter for p in subset])
    labels = np.array([p.oid for p in subset])
    # Approximate separation projected to a common range. The Z term preserves
    # distinct parts stacked one behind another. Avoid over-penalizing thin neighbours.
    d = np.minimum(dia[:, None], dia[None, :])
    xy = (
        np.linalg.norm(ray[:, None] - ray[None], axis=2)
        * (2 * z[:, None] * z[None, :] / (z[:, None] + z[None, :]))
        / d
    )
    dz = (z[:, None] - z[None, :]) / d
    same = labels[:, None] == labels[None, :]
    conflict = np.where(
        same,
        4.5 * np.exp(-0.5 * ((xy / 0.115) ** 2 + (dz / 0.24) ** 2)),
        5.5 * np.exp(-0.5 * ((xy / 0.116) ** 2 + (dz / 0.155) ** 2)),
    )
    score = np.log(np.maximum([p.score for p in subset], 1.0e-16))
    penalty = np.zeros(len(subset))
    for _ in range(min(len(subset), sum(needs.values()))):
        k = int(np.argmax(score - penalty))
        if not np.isfinite(score[k]):
            break
        p = subset[k]
        o = p.oid
        slots[o].append(p)
        score[k] = -np.inf
        if len(slots[o]) == needs[o]:
            score[labels == o] = -np.inf
        penalty = np.maximum(penalty, conflict[k])
    return slots


def complete(slots, needs, prior):
    """Additional single-camera localization hypotheses may fill only real quota gaps."""
    taken = [p for choices in slots.values() for p in choices]
    added = 0
    for p in prior:
        if p.oid not in needs or len(slots[p.oid]) >= needs[p.oid] or p.score <= 0:
            continue
        if any(
            np.linalg.norm(p.center - x.center)
            < (0.17 if p.oid == x.oid else 0.10) * min(p.diameter, x.diameter)
            for x in taken
        ):
            continue
        slots[p.oid].append(p)
        taken.append(p)
        added += 1
    return added


def by_id(rows):
    out = defaultdict(list)
    for p in rows:
        out[p.oid].append(p)
    return out


def select(records, needs, prior, raw_prior, arm):
    slots = select_frame(records, needs, arm == "guard")
    swaps = 0
    if arm == "guard":
        # Only carry a prior guarded rescue to an unchanged or still-weak slot.
        # Support is from the same observation and sensor modality.
        known = by_id(prior)
        originals = by_id(raw_prior)
        for o, current in slots.items():
            old = originals[o]
            # A prior from the original detection pool is not an independent rescue.
            origins = {(p.R, p.t) for p in old}
            for rank, cand in enumerate(known[o][: len(current)]):
                if rank >= len(old) or (cand.R, cand.t) in origins:
                    continue
                ref = old[rank]
                here = current[rank]
                if here.score > max(0.018, 1.27 * ref.score):
                    continue
                if (
                    np.linalg.norm(here.center - ref.center) > 0.14 * here.diameter
                    and here.score > 0.018
                ):
                    continue
                if any(
                    p is not here
                    and np.linalg.norm(p.center - cand.center)
                    < (0.17 if p.oid == o else 0.10) * min(p.diameter, cand.diameter)
                    for lst in slots.values()
                    for p in lst
                ):
                    continue
                current[rank] = cand
                swaps += 1
    initial = sum(map(len, slots.values()))
    added = complete(slots, needs, prior) if initial < sum(needs.values()) else 0
    return slots, added, swaps
