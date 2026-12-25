"""RGB-only joint camera/object optimization for registered static blocks."""

import numpy as np
from collections import defaultdict
from .pixel import Pixels
from .volumes import Volumes, Surfaces
from . import bundle, epipolar, consistency, decide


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


def compete(rows, models):
    order = sorted(rows, key=lambda q: -q[1])
    o = np.array([r[0] for r in order])
    p = np.array([r[1] for r in order], float)
    C = np.array(
        [
            np.reshape(r[2], (3, 3)) @ models[r[0]][0].bounds.mean(0) + r[3]
            for r in order
        ]
    )
    diam = np.array([models[k][1]["diameter"] for k in o])
    pos = C[:, :2] / C[:, 2:]
    z = C[:, 2]
    lateral = (
        np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        * np.sqrt(z[:, None] * z[None])
        / diam[:, None]
    )
    axial = abs(z[:, None] - z[None]) / diam[:, None]
    energy = (lateral / 0.115) ** 2 + (axial / 0.203) ** 2
    candidate = np.tril(
        (o[:, None] == o[None]) & (energy < 3.4) & (p[None] > 0.009), -1
    )
    if not candidate.any():
        return order, 0
    # Preserve the leading supported mode at every site. Never delete alternatives.
    overlap = np.exp(-0.75 * energy) * candidate
    strength = np.minimum(p / (p + 0.055) * 1.27, 1.0)
    changed = 0
    for i in np.flatnonzero(candidate.any(1)):
        weight = np.exp(-3.75 * np.max(overlap[i] * strength))
        p[i] *= weight
        strength[i] *= weight
        changed += 1
    return (
        sorted(
            [(r[0], float(p[i]), r[2], r[3]) for i, r in enumerate(order)],
            key=lambda u: -u[1],
        ),
        changed,
    )


class Assets:
    def __init__(self, obs):
        self.models = obs.models
        self.views = obs.views

    def image(self, key):
        v = self.views[key[1]]
        return v.K, v.rgb

    def masks(self, key, step):
        dets = self.views[key[1]].detections
        return [d.mask[::step, ::step] for d in dets], [
            (i, d.oid, d.score) for i, d in enumerate(dets)
        ]


def refine_component(obs, frames, transforms, device, estimated):
    """Apply RGB bundle refinement and return supported proposals in their own cameras."""
    ids = sorted(transforms)
    if len(ids) < 3 or any(obs.views[i].depth is not None for i in ids):
        return {}
    if len({obs.views[i].rgb.shape for i in ids}) != 1:
        return {"fallback": "mixed-resolution rig"}
    raw = {}
    nodes = []
    info = {}
    for i in ids:
        raw[0, i] = [
            (p["obj_id"], p["score"], p["R"], p["t"]) for p in frames[i]["poses"]
        ]
        m = np.linalg.inv(transforms[i])
        nodes.append(
            dict(
                im=i,
                Rcw=m[:3, :3],
                tcw=m[:3, 3],
                reliability=frames[i].get("reliability", 1.0),
            )
        )
    for o, (mesh, meta) in obs.models.items():
        rec = dict(meta)
        for k, a, b in zip("xyz", mesh.bounds[0], mesh.extents):
            rec["min_" + k] = a
            rec["size_" + k] = b
        info[str(o)] = rec
    block = dict(scene=0, frames=nodes)
    keys, cams, observations, tracks = bundle.init(block, raw, info)
    if len(tracks) < 2:
        return {"fallback": "insufficient shared tracks"}
    rig = bundle.Rig(block, tracks, cams, observations, info)
    rig.fixed = not estimated
    for eps in (0.05, 0.025, 0.016, 0.013, 0.011, 0.010):
        rig.update(rig.centers(eps))
    bank = Surfaces(Assets(obs), device)
    x = optimize(bank, Volumes(bank), keys, rig, tracks)
    stats = {"tracks": len(tracks)}
    if estimated:
        store = {k: epipolar.describe(obs.views[k[1]]) for k in keys}
        matches = dict(
            epipolar.edges(pair, store) for pair in sorted(epipolar.request(x))
        )
        x, stats["epipolar"] = epipolar.align(x, matches)
        cameras = []
        for E, B in zip(x["E"], x["B"]):
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = E, B
            cameras.append(m)
        for i, m in zip(ids, cameras):
            transforms[i] = cameras[0] @ np.linalg.inv(m)
    x, stats["scale_shift"] = recenter(x, raw)
    x = consistency.corroborate(x, raw, info)
    merged, _ = decide.merge(x, raw, info, "photo")
    stats["merged_views"] = len(merged)
    for key, rows in merged.items():
        rows = [r for r in rows if r[3][2] > 0 and np.isfinite(r[1])]
        if not rows:
            continue
        ranked, count = compete(rows, obs.models)
        frames[key[1]]["scene_poses"] = [
            dict(
                obj_id=int(o),
                score=float(p),
                R=list(r),
                t=list(t),
                evidence=dict(origin="scene_rgb"),
            )
            for o, p, r, t in ranked
        ]
        frames[key[1]]["trace"]["soft_duplicates"] = count
    return stats
