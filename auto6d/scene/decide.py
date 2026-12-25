"""Per-camera RGB-only posterior proposals. All decisions use geometric/visual criteria."""

from collections import Counter, defaultdict
import numpy as np
from .tracks import project_rotation, Symmetry


def assess(x):
    same = x["after"][:, :, 1]
    opp = x["after"][:, :, 2]
    any_m = x["after"][:, :, 0]
    vis, frac, pixels = np.moveaxis(x["after"][:, :, 4:], -1, 0)
    votes = np.maximum(x["votes"], x["raw_votes"] * 0.78)
    if "evidence" in x:
        votes = 0.59 * votes + 0.41 * x["evidence"]
    edges = 0.76 * x["fit"] + 0.24 * x["past"][..., -2:].mean(-1)
    high = (votes > 0.12).sum(1)
    w = (
        np.minimum(1.0, vis / 0.46)
        * np.clip(frac * 1.4, 0, 1)
        * np.clip(pixels / 89, 0.0, 1.0)
    )

    def avg(q):
        return np.sum(w * q, axis=1) / np.maximum(0.8, w.sum(1))

    agreement = avg(votes)
    texture = avg(edges)
    strength = avg(0.64 * any_m + 0.36 * same)
    stable = np.clip(1.15 - x["spread"] / 0.21, 0.46, 1.0)
    score = (
        0.64 * agreement
        + 0.21 * avg(votes > 0.12)
        + 0.15 * np.sqrt(agreement * votes.max(1))
    ) * stable
    score *= np.exp(
        np.clip(0.73 * (strength - 0.45) + 1.3 * (texture - 0.16), -0.7, 0.74)
    )
    score *= 0.56 + 0.44 * np.minimum(1.0, high / 5.0)
    confidence = score[:, None] * (0.55 + 0.45 * np.minimum(1, votes / 0.52))
    confidence *= np.exp(
        np.clip(
            0.54 * (same - 0.38) + 0.60 * (any_m - 0.42) + 1.72 * (edges - 0.18),
            -1.3,
            0.78,
        )
    )
    confidence *= np.clip((w + 0.16 + 0.22 * (votes > 0.08)) / 0.85, 0.06, 1.0)
    confidence *= np.where((any_m < 0.25) & (votes < 0.04) & (edges < 0.12), 0.14, 1.0)
    confidence *= np.where((any_m < 0.17) & (votes < 0.13), 0.22, 1.0)
    confidence *= np.where((vis < 0.04) & (votes < 0.06), 0.06, 1.0)
    confidence *= np.clip(x["confidence"][None, :] * 1.65, 0.43, 1.0)
    confidence *= np.where((pixels < 32) & (votes < 0.1), 0.0, 1.0)
    keep = (
        (agreement > 0.041)
        & (high >= 2)
        & ((strength > 0.22) | (texture > 0.15) | (agreement > 0.25))
    )
    if "evidence" in x:
        model = avg(x["evidence"])
        test = avg((any_m - 0.47) * np.clip(edges / 0.28, 0.1, 1))
        confidence *= np.exp(
            0.46 * (model + 0.66 * test - 0.40)[:, None]
            + 0.25 * (x["evidence"] - model[:, None])
        )
    return confidence * keep[:, None], score, keep


def merge(x, rows, info, style):
    q, g, valid = assess(x)
    R = x["R"].copy()
    t = x["t"].copy()
    C = x["C"].copy()
    d = x["diam"]
    ids = x["labels"]
    mid = x["mid"]
    # Independent evidence to damp changes at poorly conditioned sites.
    sym = {o: Symmetry(info[str(o)]) for o in set(ids)}
    score = Counter()
    out = {}
    for j, key in enumerate(x["keys"]):
        raw = rows[key]
        by = defaultdict(list)
        for o, p, a, b in raw:
            by[o].append((p, a, b))
        s = q[:, j].copy()
        if np.count_nonzero(s > 0.042) < 2:
            continue
        # Give globally coherent sites preference over a local spurious high mode.
        order = np.argsort(-np.sqrt(s * (s + 0.75 * g)), kind="stable")
        strong = []
        other = []
        extras = Counter()
        for i in order:
            if s[i] < 0.0028:
                continue
            rival = [k for k in strong if x["conflict"][i, k] > 0.12]
            if not rival:
                strong.append(i)
            elif not any(ids[k] == ids[i] for k in rival) and extras[rival[0]] < 2:
                k = rival[0]
                if s[i] < 0.12 * s[k] and g[i] < 0.12 * g[k]:
                    continue
                other.append(i)
                extras[k] += 1
                s[i] *= 0.2 + 0.43 * min(1, np.sqrt(s[i] / s[k]))
        if len(strong) < 2:
            continue
        reliability = min(1.0, np.sum(s[strong]) / 0.9)
        if reliability < 0.14:
            continue
        primary = np.asarray(strong)
        expected = []
        for i in strong + other:
            r = R[i, j]
            c = C[i, j]
            o = ids[i]
            # Retain single-image direction information without changing the recovered depth excessively.
            if by[o] and style != "rigid":
                w, a, b = map(np.asarray, zip(*by[o]))
                a = a.reshape(-1, 3, 3)
                aligned, angle = sym[o].aligned(a, r)
                xyz = a @ mid[i] + b
                ray = xyz / np.maximum(xyz[:, 2:], 1)
                lateral = np.linalg.norm(ray * c[2] - c, axis=1) / d[i]
                dz = abs(xyz[:, 2] - c[2]) / d[i]
                w = w / (w + 0.32)
                conf = w * np.exp(
                    -0.5 * ((lateral / 0.039) ** 2 + (dz / 0.16) ** 2 + angle / 0.30**2)
                )
                k = np.argmax(conf)
                if conf[k] > 0.025:
                    a0 = conf[k]
                    r = project_rotation(r + 0.31 * a0 * (aligned[k] - r))
                    c = c + 0.42 * a0 * (ray[k] * c[2] - c) + 0.13 * a0 * (xyz[k] - c)
            expected.append(
                (int(o), float(s[i]), r.ravel().tolist(), (c - r @ mid[i]).tolist())
            )
        for o, p, a, b in raw:
            if p < 1.0e-6:
                continue
            if o in sym:
                m = sym[o].mid
            else:
                meta = info[str(o)]
                m = np.array(
                    [meta["min_" + axis] + meta["size_" + axis] / 2 for axis in "xyz"]
                )
            center = np.reshape(a, (3, 3)) @ m + b
            div = np.minimum(d[primary], info[str(o)]["diameter"])
            shift = C[primary, j] - center
            ray = (
                np.linalg.norm(
                    C[primary, j] - center * (C[primary, j, 2:] / center[2]), axis=1
                )
                / div
            )
            gap = np.linalg.norm(shift, axis=1) / div
            same = ids[primary] == o
            matched = primary[same & (gap < 0.32) & (ray < 0.12) & (s[primary] > 0.021)]
            if len(matched):
                if p > 0.27 and s[matched].max() < 0.20 and p > 3.5 * s[matched].max():
                    expected.append((o, 0.33 * p / (p + 0.32), a, b))
                continue
            scale = 0.16 + 0.29 * (1 - reliability)
            if np.any((gap < 0.28) & (ray < 0.14) & (s[primary] > 0.20)):
                scale *= 0.14
            elif p > 0.45:
                scale = max(scale, 0.41)
            expected.append((o, scale * p / (p + 0.32), a, b))
        out[key] = sorted(expected, key=lambda z: -z[1])[:100]
        score.update(active=1, primary=len(strong), secondary=len(other))
    return out, score
