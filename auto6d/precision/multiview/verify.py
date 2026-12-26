"""Cross-view tests of neural 6D hypotheses with the original registered depth maps."""

import numpy as np
from auto6d.scene.tracks import Track, Symmetry
from .surface import Geometry


def proposed(jobs, cams, models, count):
    tracks = []
    details = []
    for index, req in enumerate(jobs):
        o = req["oid"]
        used = [a for a, b in req["indices"]]
        first = used[0]
        E, B = cams[first]
        sym = Symmetry(models[str(o)])
        candidates = []
        count[req["kind"]] += 1
        count[f"views_{len(used)}"] += 1
        if len(cams) <= len(used):
            continue
        for row in req["rows"]:
            if row["quality"] < 0.025 or row["fit"] < 0.25:
                continue
            R = E.T @ np.reshape(row["R"], (3, 3))
            c = E.T @ (np.asarray(row["t"]) - B) + R @ sym.mid
            radius = 0.51 if req["kind"] == "recover" else 0.23
            if np.linalg.norm(c - req["center"]) > radius * sym.d:
                continue
            if any(
                sym.aligned(R[None], m.R)[1][0] < 0.045
                and np.linalg.norm(m.c - c) < 0.06 * sym.d
                for m in candidates
            ):
                continue
            votes = np.zeros(len(cams))
            votes[used] = np.clip(np.array(row["support"]) * row["quality"], 0, 1)
            m = Track(o, R, c, sym.d, sym.mid, votes, 0.04, len(used))
            tracks.append(m)
            candidates.append(m)
            details.append((index, req, row))
            if len(candidates) == 2:
                break
    count["neural_modes"] += len(tracks)
    return tracks, details


def quality(y, valid):
    contact, free, sharp, known, exposed, frac = np.moveaxis(y, -1, 0)
    useful = valid & (frac > 0.12) & (known > 0.1) & (exposed > 0.075)
    weight = np.where(useful, np.minimum(0.85, exposed), 0)
    denom = weight.sum(1) + 0.05
    fit = (contact + 0.50 * sharp - 1.1 * free) / (exposed + 0.03)
    ratio = (fit * weight).sum(1) / denom
    seen = ((contact > 0.13) & useful & (fit > 0.72)).sum(1)
    negative = (free * weight).sum(1) / denom
    return ratio, negative, seen


def verify(bank, frames, cams, jobs, info, stats):
    tracks, details = proposed(jobs, cams, info, stats)
    if not tracks:
        return []
    geo = Geometry(bank, frames, tracks, cams)
    pre = geo.measure(False)[0]
    outside = np.ones(pre.shape[:2], bool)
    for i, (_, job, _) in enumerate(details):
        outside[i, [v for v, _ in job["indices"]]] = False
    # Independent check BEFORE refitting. A large unexplained region is a negative vote.
    fit, free, seen = quality(pre, outside)
    eligible = (fit > 0.58) & (free < 0.18) & (seen >= np.minimum(2, outside.sum(1)))
    stats["heldout_pass"] += int(eligible.sum())
    if not eligible.any():
        return []
    ids = np.flatnonzero(eligible)
    geo = Geometry(bank, frames, [tracks[i] for i in ids], cams)
    for _ in range(5):
        geo.update("objects")
    post = geo.measure(False)[0]
    R, t = geo.projected()
    a, f, m = quality(post, np.ones(post.shape[:2], bool))
    # Re-check across the complete scene after refinement.
    selected = {}
    for k, i in enumerate(ids):
        loc, job, row = details[i]
        tr = tracks[i]
        o = tr.oid
        if a[k] < 0.76 or f[k] > 0.135 or m[k] < min(3, len(cams)):
            continue
        key = float(a[k] + 0.115 * row["quality"] + 0.075 * row["fit"] - 0.5 * f[k])
        if loc in selected and selected[loc][0] >= key:
            continue
        tr.R = geo.R[k]
        tr.c = geo.C[k]
        visibility = post[k, :, 0]
        weights = np.clip(visibility / 0.34, 0, 1) * np.clip(
            (visibility - 0.85 * post[k, :, 1]) / (post[k, :, 4] + 0.02), 0, 1
        )
        # A single multi-view prediction never counts as several independent learned votes.
        prior = np.clip(
            (0.12 + 0.72 * row["quality"]) * (0.45 + 0.55 * row["fit"]), 0.02, 0.94
        )
        trust = np.clip((a[k] - 0.70) / 0.46, 0.12, 1.0) * np.exp(-3.0 * f[k])
        conf = prior * trust * (0.58 + 0.42 * job["strength"])
        score = (
            conf
            * weights
            * (0.65 + 0.35 * np.minimum(1, post[k, :, 2] / (visibility + 0.025) * 1.55))
        )
        if score.max() < 0.024:
            continue
        selected[loc] = (
            key,
            dict(
                oid=o,
                R=R[k],
                t=t[k],
                C=geo.C[k],
                world_R=geo.R[k],
                d=tr.d,
                mid=tr.mid,
                ratio=a[k],
                free=f[k],
                score=score,
                values=post[k],
                quality=row["quality"],
                kind=job["kind"],
                origin=job["origin"],
            ),
        )
    stats["verified"] += len(selected)
    return [v[1] for v in selected.values()]
