"""Estimate a group of object poses in a jointly calibrated RGB-D scene."""

import numpy as np
from auto6d.scene.tracks import cluster
from .surface import Geometry


def assess(values, votes):
    contact, free, sharp, known, exposed, frame = np.moveaxis(values, 2, 0)
    visible = np.minimum(1.0, contact + free)
    w = visible**1.1
    avg = lambda x: (x * w).sum(1) / (w.sum(1) + 0.25)
    consensus = avg(votes)
    trust = np.clip(
        (contact + 0.40 * sharp - 0.26 * free) / (visible + 0.035), 0.0, 1.0
    )
    fitness = (sharp + 0.34 * contact - 0.75 * free) / (visible + 0.07)
    good = avg(trust)
    size = (votes > 0.075).sum(1)
    coverage = ((votes > 0.1) * w).sum(1) / (w.sum(1) + 0.45)
    vote = (
        (consensus + 0.09 * coverage)
        * np.sqrt(good)
        * (0.64 + 0.36 * np.minimum(1.0, size / 5.0))
    )
    quality = vote[:, None] * (0.65 + 0.35 * votes) * np.exp(0.68 * (fitness - 0.46))
    quality *= np.clip(visible / 0.10, 0.25, 1.0)
    quality *= 0.14 + 0.86 * np.clip(trust / 0.46, 0, 1)
    quality *= np.where((contact < 0.018) & (votes < 0.15), 0.14, 1.0)
    quality *= np.where(known < 0.10, np.where(votes > 0.2, 0.65, 0.12), 1.0)
    quality[(frame < 0.04) | ((visible < 0.045) & (votes < 0.10))] = 0
    return quality, good, consensus, fitness


def pick(geo, raw, post, base):
    R0, t0 = base
    R1, t1 = geo.projected()
    votes = geo.votes
    before, _, _, q0 = assess(raw, votes)
    after, _, _, q1 = assess(post, votes)
    # Avoid correlated degradation when many cameras see the same occluder.
    choose = (q1 + 0.035 >= q0) & (
        (after.sum(1) + 0.007 >= 0.96 * before.sum(1))[:, None]
    )
    R = np.where(choose[..., None, None], R1, R0)
    t = np.where(choose[..., None], t1, t0)
    values = np.where(choose[..., None], post, raw)
    score, trust, consensus, fit = assess(values, votes)
    return R, t, values, score, trust, consensus, fit


def fuse(block, frames, info, bank, volume, images):
    records = block["frames"]
    cams = [(np.array(a["Rcw"]), np.array(a["tcw"])) for a in records]
    keys = [(block["scene"], f["im"]) for f in records]
    single = [frames[k] for k in keys]
    tracks = cluster(single, cams, info)
    if len(tracks) < 2:
        return None
    tracks = [m for m in tracks if m.support > 0.075]
    if len(tracks) < 2:
        return None
    geo = Geometry(bank, images, tracks, cams)
    base = geo.projected()
    before = geo.measure(False)[0]
    for stage in ["objects", "camera", "objects", "camera", "objects"]:
        geo.update(stage)
    after = geo.measure(False)[0]
    R, t, y, score, trust, consensus, fit = pick(geo, before, after, base)
    accepted = (trust > 0.28) & (consensus > 0.042) & (score.max(1) > 0.025)
    support = (score > 0.065).sum(0)
    v = volume.conflicts(tracks)
    out = dict(
        keys=keys,
        R=R,
        t=t,
        score=score,
        votes=geo.votes,
        values=y,
        conflict=v,
        labels=np.array([int(m.oid) for m in tracks]),
        diam=geo.diameter,
        mid=geo.mid,
        counts=np.array([m.count for m in tracks]),
        trust=trust,
        consensus=consensus,
        accepted=accepted,
        history=geo.history,
        support=support,
        confidence=np.array([a["reliability"] for a in records]),
        raw_R=base[0],
        raw_t=base[1],
        raw_values=before,
    )
    return out
