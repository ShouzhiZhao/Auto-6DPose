"""Use independent mask agreement and neural confirmations to rank each physical site."""

import numpy as np
from collections import Counter
from .polish import interpolate
from auto6d.scene.tracks import Symmetry, project_rotation
from .compete import decide
from .regroup import assigned
from .verify import quality


def cross_mask(x, m):
    own = np.zeros_like(x["score"])
    anymask = np.zeros_like(own)
    other = np.zeros_like(own)
    overlap = np.zeros_like(own)
    for j, entries in enumerate(assigned(x, m)):
        for i, o, k, s, ov in entries:
            anymask[i, j] = max(anymask[i, j], s)
            overlap[i, j] = max(overlap[i, j], ov)
            if x["labels"][i] == o:
                own[i, j] = max(own[i, j], s)
            else:
                other[i, j] = max(other[i, j], s)
    matched, free, sharp, known, area, frame = np.moveaxis(x["values"], 2, 0)
    w = np.minimum(matched, 0.60) * (anymask > 0.0)
    avg = lambda v: (w * v).sum(1) / (w.sum(1) + 0.7)
    # Mask shape can be informative even when its initial CAD name was wrong.
    shape = avg(overlap - 0.58)
    label = avg(own - 0.48 * other)
    consistency = (sharp - 0.75 * free) / (area + 0.075)
    reliable = avg(consistency - 0.39)
    global_gain = 0.46 * shape + 0.21 * label + 0.42 * reliable
    local_gain = 0.30 * (own - avg(own)[:, None]) + 0.18 * (
        overlap - avg(overlap)[:, None]
    ) * (anymask > 0)
    return np.clip(global_gain[:, None] + local_gain, -0.52, 0.46)


def blend(x, jobs, info, stats):
    n = x["labels"]
    Q = x["score"].copy()
    old_weight = Q.max(1)
    R = x["R"].copy()
    t = x["t"].copy()
    ref = x["raw_t"][:, 0] + (x["raw_R"][:, 0] @ x["mid"][..., None])[..., 0]
    fit, free, seen = quality(x["values"], np.ones(Q.shape, bool))
    extras = []
    already = set()
    for r in sorted(jobs, key=lambda r: -max(r["score"])):
        oid = r["oid"]
        d = r["d"]
        sym = Symmetry(info[str(oid)])
        A = np.asarray(r["R"])
        b = np.asarray(r["t"])
        center = A @ sym.mid + b
        dist = np.linalg.norm(ref - center[0], axis=1) / np.minimum(d, x["diam"])
        site = np.flatnonzero((dist < 0.19) & x["accepted"])
        same = site[n[site] == oid]
        score = np.asarray(r["score"])
        if len(same):
            _, ang = sym.aligned(x["R"][same, 0], A[0])
            close = ang < 0.18
            if close.any():
                i = same[np.argmin(np.where(close, ang + dist[same] ** 2 * 10, np.inf))]
                if i in already:
                    continue
                already.add(i)
                # Confidence rises for an independently repeated mode. Only blend if
                # held-out surface measurements are at least as good as the original.
                improve = r["ratio"] - fit[i]
                gain = np.clip(r["quality"] * (0.6 + 2.3 * improve), 0.0, 1.0)
                Q[i] *= 1 + 0.19 * gain
                Q[i] = np.maximum(Q[i], score * 0.62)
                stats["confirmed"] += 1
                if improve > 0.024 and r["quality"] > 0.2 and dist[i] < 0.085:
                    # Align the symmetry representative once for the entire rig.
                    # The aligned original and the incoming orientation are expressed
                    # in the first camera. Use the relative symmetry on the incoming track.
                    align = sym.aligned(A[:1], R[i, 0])[0][0]
                    aligned_R = A @ (A[0].T @ align)
                    alpha = np.clip(improve * 2.3, 0, 0.52) * np.clip(
                        score / 0.18, 0, 1
                    )
                    cr = R[i] @ sym.mid + t[i]
                    R[i] = project_rotation(
                        R[i] + alpha[:, None, None] * (aligned_R - R[i])
                    )
                    t[i] = cr + alpha[:, None] * (center - cr) - R[i] @ sym.mid
                    stats["blended"] += 1
                continue
            best = same[np.argmax(old_weight[same])]
            if r["ratio"] < fit[best] + 0.03 and old_weight[best] > 0.13:
                continue
        # Additional independent modes compete below verified, strong existing sites.
        if len(site):
            winner = site[np.argmax(old_weight[site])]
            better = r["ratio"] - fit[winner]
            attenuation = np.clip(np.exp(4.0 * better) * 0.43, 0.09, 1.0)
            if old_weight[winner] > 0.25 and better < 0.03:
                attenuation *= 0.48
        else:
            attenuation = 0.84
        # A smooth planar background can explain projected depth for an object that
        # is not present. Require independent neural support to displace a track.
        attenuation *= np.clip(r["quality"] / 0.40, 0.10, 1.0) ** 1.5
        if score.max() * attenuation < 0.017:
            continue
        extras.append((oid, A, b, score * attenuation, center, d))
        stats["additional_" + r["kind"]] += 1
    return dict(x, R=R, t=t, score=Q), extras


def forward(x, m, jobs, raw, info):
    stats = Counter()
    r = interpolate(x, raw, info)
    r = dict(r, score=r["score"] * np.exp(cross_mask(x, m)))
    r, extras = blend(r, jobs, info, stats)
    pred, counts = decide(r, raw, info)
    stats.update(counts)
    if extras:
        for j, key in enumerate(x["keys"]):
            if key not in pred:
                continue
            kept = []
            for o, A, b, s, c, d in sorted(extras, key=lambda r: -r[3][j]):
                if s[j] < 0.009 or b[j, 2] <= 0:
                    continue
                if any(
                    o == oi and np.linalg.norm(ci - c[j]) < 0.195 * d for oi, ci in kept
                ):
                    continue
                kept.append((o, c[j]))
                pred[key].append(
                    (int(o), float(s[j]), A[j].ravel().tolist(), b[j].tolist())
                )
                stats["added_rows"] += 1
            pred[key] = sorted(pred[key], key=lambda row: -row[1])[:100]
    return pred, dict(stats)
