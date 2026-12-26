"""Find same-instance multiview crops without consulting object lists or given extrinsics."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def diverse(slots, cams, c, limit=4):
    directions = {}
    for j in slots:
        R, t = cams[j]
        vec = -(t @ R) - c
        directions[j] = vec / max(1.0e-6, np.linalg.norm(vec))
    out = []
    while len(out) < min(limit, len(slots)):

        def value(j):
            angle = min(
                [np.linalg.norm(directions[j] - directions[v]) for v in out] + [0.65]
            )
            return slots[j][0] * (0.52 + 0.48 * min(angle / 0.46, 1.0))

        out.append(max((j for j in slots if j not in out), key=value))
    return [[j, slots[j][1]] for j in out]


def assigned(x, m):
    # Permit multiple pose modes at a site. Resolve different same-CAD sites before voting.
    for frame in m["obs"]:
        kept = []
        owner = {}
        for row in sorted(frame, key=lambda u: (u[4], u[3]), reverse=True):
            i, o, ix, s, ov = row
            best = owner.setdefault((o, ix), i)
            if best == i or x["conflict"][best, i] > 0.115:
                kept.append(row)
        yield kept


def requests(x, m, cams, info):
    v = len(cams)
    if v < 4:
        return []
    todo = []
    labels = x["labels"]
    R, T = cams[0]
    C = (x["raw_t"][:, 0] + (x["raw_R"][:, 0] @ x["mid"][..., None])[..., 0] - T) @ R
    d = x["diam"]
    q = x["score"] * x["accepted"][:, None]
    mass = q.sum(1)
    groups = []
    used = set()
    for i in np.argsort(-mass, kind="stable"):
        if i in used or q[i].max() < 0.046:
            continue
        cluster = np.flatnonzero(
            (np.linalg.norm(C - C[i], axis=1) < 0.205 * np.minimum(d, d[i]))
            | (x["conflict"][i] > 0.28)
        )
        members = [int(k) for k in cluster if k not in used]
        used.update(members)
        groups.append((int(i), members))
    entries = defaultdict(list)
    for j, frame in enumerate(assigned(x, m)):
        for idx, oid, mask, s, ov in frame:
            if ov >= 0.41:
                entries[idx].append((j, oid, mask, s, ov))
    for i, members in groups:
        source = defaultdict(dict)
        general = {}
        for k in members:
            for j, o, index, s, ov in entries[k]:
                val = 0.52 * s + 0.48 * ov
                if val > source[o].get(j, (0,))[0]:
                    source[o][j] = (val, index)
                if val > general.get(j, (0,))[0]:
                    general[j] = (val, index)
        if len(general) < 2:
            continue
        primary = int(labels[i])
        support = {
            o: sum(t[0] ** 2 for t in slots.values())
            for o, slots in source.items()
            if len(slots) >= 2
        }
        strongest = max(support.values(), default=0.0)
        alt = [
            o
            for o in sorted(support, key=support.get, reverse=True)
            if o != primary
            and support[o] >= max(0.48, 0.12 * strongest)
            and str(o) in info
            and 0.53 <= info[str(o)]["diameter"] / d[i] <= 1.85
        ]
        disagree = any(mass[k] > 0.055 * mass[i] and k != i for k in members)
        best = float(x["trust"][i])
        # Revisit only ambiguous, weak, or disputed sites.
        if disagree or alt or best < 0.78 or q[i].max() < 0.27:
            for o in [primary] + alt[:2]:
                own = source.get(o, {})
                slots = {j: (y * 0.82, ix) for j, (y, ix) in general.items()}
                for j, a in own.items():
                    if a[0] >= slots[j][0] * 0.88:
                        slots[j] = a
                if len(slots) < 2:
                    continue
                score = (support.get(o, 0) + 0.35) / (strongest + 0.35)
                priority = score * (0.85 if o == primary else 1.1) + min(
                    mass[i] / v, 0.4
                )
                todo.append(
                    dict(
                        kind="recheck" if o == primary else "relabel",
                        origin=i,
                        oid=o,
                        center=C[i].tolist(),
                        indices=diverse(slots, cams, C[i]),
                        strength=score,
                        priority=priority,
                    )
                )
    orphans = defaultdict(list)
    for j, c, r, lines in m["orphans"]:
        for o, s, idx in lines:
            if str(o) not in info:
                continue
            ratio = r / info[str(o)]["diameter"]
            if 0.045 < ratio < 0.49 and s >= 0.28:
                orphans[o].append((j, c, idx, s))
    seeds = []
    for o, pts in orphans.items():
        if len(pts) < 3:
            continue
        scale = info[str(o)]["diameter"]
        cloud = np.array([p[1] for p in pts])
        tree = cKDTree(cloud)
        for i, items in enumerate(tree.query_ball_point(cloud, 0.21 * scale)):
            if len(items) < 3:
                continue
            slots = {}
            for a in items:
                j, _, ix, s = pts[a]
                weight = s * np.exp(
                    -0.5 * (np.linalg.norm(cloud[i] - cloud[a]) / (0.165 * scale)) ** 2
                )
                if weight > slots.get(j, (0.22,))[0]:
                    slots[j] = (float(weight), ix)
            if len(slots) < 3:
                continue
            s = sum(value for value, ix in slots.values())
            if s < 1.45:
                continue
            seeds.append((s, o, cloud[i], scale, slots))
    saved = []
    for s, o, center, scale, slots in sorted(seeds, key=lambda r: -r[0]):
        if any(
            oo == o and np.linalg.norm(center - b) < scale * 0.35 for oo, b in saved
        ):
            continue
        if any(
            labels[i] == o
            and np.linalg.norm(center - C[i]) < scale * 0.32
            and q[i].max() > 0.12
            for i, _ in groups
        ):
            continue
        saved.append((o, center))
        todo.append(
            dict(
                kind="recover",
                origin=-1,
                center=center.tolist(),
                oid=int(o),
                indices=diverse(slots, cams, center),
                strength=min(1.0, s / (0.22 * v + 2)),
                priority=0.48 + min(1.0, s / (0.18 * v + 1)),
            )
        )
        if len(saved) >= min(7, max(1, v // 7)):
            break
    final = []
    claimed = set()
    for job in sorted(todo, key=lambda j: -j["priority"]):
        # Alternate identities may share crops at the same site, not different instances of the same ID.
        assoc = {(job["oid"], j, index) for j, index in job["indices"]}
        if assoc & claimed:
            continue
        claimed.update(assoc)
        final.append(job)
        if len(final) >= min(24, max(3, v // 2)):
            break
    return final
