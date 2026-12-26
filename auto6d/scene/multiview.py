"""RGB-only joint camera/object optimization for registered static blocks."""

import numpy as np
from collections import defaultdict
from .pixel import Pixels


def triplets(z):
    return np.stack([q for q in z], -1)


def optimize(bank, vol, keys, rig, tracks):
    pix = Pixels(bank, rig, keys)
    conf = vol.conflicts(tracks)
    prior = rig.prob
    before = pix.overlap(conf)
    early = rig.projected()
    a = before[..., 0]
    area = before[..., 4]
    mass = np.clip(a / 0.54, 0.0, 1.0)
    certainty = np.clip((prior - 0.03) / 0.45, 0, 1)
    gain = (0.27 * mass + 0.73 * certainty) * np.clip(area / 0.32, 0.16, 1.0)
    gain *= np.clip(rig.reliability[None, :] / 0.52, 0.38, 1.0)
    # Do not use precision-weighted votes from a large cluster to suppress neighbours.
    gain *= np.clip(np.sqrt(prior.sum(1) / 1.5), 0.25, 1.0)[:, None]
    edges = []
    for side, radius in [
        (112, 1.43),
        (128, 1.24),
        (144, 1.05),
        (160, 0.97),
        (176, 0.90),
        (192, 0.83),
        (208, 0.8),
    ]:
        s, h = pix.edges(side, radius)
        if not np.isfinite(h).all():
            raise ValueError("Non-finite RGB alignment residual")
        edges.append(s)
        w = (0.28 + 0.72 * np.clip((s + 0.03) / 0.235, 0, 1)) * gain
        # Let independent contour residuals move all cameras, while retaining angular ray priors.
        M = h * w[..., None, None] + 0.058 * rig.centers(0.014)
        rig.update(M, slow=True)
    score, _ = pix.edges(176, 1.0, False)
    after = pix.overlap(conf)
    R, t, C = rig.projected()
    return dict(
        keys=keys,
        R=R,
        t=t,
        C=C,
        initial_R=early[0],
        initial_t=early[1],
        initial_C=early[2],
        fit=score,
        past=triplets(edges),
        before=before,
        after=after,
        raw_votes=np.stack([m.votes for m in tracks]),
        votes=prior,
        labels=rig.labels,
        mid=rig.mid,
        confidence=rig.reliability,
        diam=rig.d,
        conflict=conf,
        anchor=rig.anchors,
        obs=rig.obs,
        spread=np.array([m.spread for m in tracks]),
        E=rig.E,
        B=rig.B,
    )


def recenter(x, raw):
    C = x["C"].copy()
    mid = x["mid"]
    d = x["diam"]
    n, v = x["votes"].shape
    # Use high-confidence, well-projected, one-to-one centre observations.
    obs = np.full((n, v), np.nan)
    for j, k in enumerate(x["keys"]):
        groups = defaultdict(list)
        for o, p, R, t in raw[k]:
            if p > 0.14:
                groups[o].append((p, R, t))
        used = set()
        for i in np.argsort(-x["votes"][:, j], kind="stable"):
            if x["votes"][i, j] < 0.22:
                continue
            o = x["labels"][i]
            if not groups[o]:
                continue
            q, R, t = map(np.asarray, zip(*groups[o]))
            q = q / (q + 0.31)
            p = R.reshape(-1, 3, 3) @ mid[i] + t
            z = C[i, j, 2]
            dist = np.linalg.norm(p * z / p[:, 2:] - C[i, j], axis=1) / d[i]
            residual = np.log(p[:, 2] / z)
            agree = np.exp(
                -np.minimum(40.0, 0.5 * ((dist / 0.032) ** 2 + (residual / 0.037) ** 2))
            )
            l = np.argmax(q * agree)
            if (
                q[l] * agree[l] > 0.125
                and abs(residual[l]) < 0.052
                and (o, l) not in used
            ):
                obs[i, j] = residual[l]
                used.add((o, l))
    good = np.isfinite(obs)
    weights = good.sum(1) >= min(4, max(2, v // 7))
    reliable = good & weights[:, None]
    if reliable.sum() < 6:
        return x, 0.0
    dz = obs[reliable]
    err = float(np.median(dz))
    spread = float(np.percentile(abs(dz - err), 55))
    ratio = np.clip(abs(err) / max(spread, 0.003), 0.0, 1.0)
    clean = np.clip((np.mean(np.sign(dz) == np.sign(err)) - 0.52) / 0.29, 0, 1)
    cap = np.clip((len(dz) - 6) / 30, 0.1, 1)
    shared = err * cap * (0.34 + 0.62 * clean * ratio)
    offsets = np.full((n, v), shared)
    # Simultaneous translation bias of many silhouettes is weak evidence about
    # their metric scale. Retain their relative 3-D shifts and monocular distances.
    for i in np.flatnonzero(weights):
        local = np.median(obs[i, good[i]])
        gain = np.clip(good[i].sum() / 12, 0.0, 1.0)
        offsets[i] += gain * (0.16 + 0.18 * clean) * np.clip(local - err, -0.013, 0.013)
    for j in range(v):
        k = reliable[:, j]
        if k.sum() >= 3:
            offsets[:, j] += 0.19 * np.clip(
                np.median(obs[k, j] - offsets[k, j]), -0.012, 0.012
            )
    value = np.clip(offsets, -0.036, 0.036)
    step = C * np.expm1(value[..., None])
    return dict(x, C=C + step, t=x["t"] + step), float(shared)
