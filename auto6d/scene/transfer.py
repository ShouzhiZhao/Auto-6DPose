"""Independent cross-view support for recovered CAD hypotheses."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from .tracks import Symmetry, project_rotation


def points(rows, bank):
    label = np.array([p[0] for p in rows])
    score = np.array([p[1] for p in rows])
    R = np.array([np.asarray(p[2]) for p in rows]).reshape(-1, 3, 3)
    T = np.array([np.asarray(p[3]) for p in rows]).reshape(-1, 3)
    C = (R @ np.stack([bank[o].mid for o in label])[:, :, None])[..., 0] + T
    return label, score, R, C


def corroborate(byview, cams, bank):
    world = defaultdict(list)
    for key, (E, B) in cams.items():
        good = [u for u in byview[key] if u[1] > 0.017]
        if not good:
            continue
        o, q, R, C = points(good, bank)
        for j in range(len(q)):
            world[o[j]].append((key, q[j], E.T @ R[j], E.T @ (C[j] - B)))
    database = {}
    for o, r in world.items():
        k, q, R, C = zip(*r)
        database[o] = k, np.asarray(q), np.asarray(R), np.asarray(C), cKDTree(C)
    return database


def prior(r, key, database, cams, bank):
    o, q, a, b = r
    sym = bank[o]
    R = np.asarray(a).reshape(3, 3)
    c = R @ sym.mid + np.asarray(b)
    if key not in cams or o not in database:
        return 0.0, c, 0, None
    E, B = cams[key]
    A = E.T @ R
    C = E.T @ (c - B)
    keys, p, U, v, tree = database[o]
    near = np.asarray(
        [i for i in tree.query_ball_point(C, 0.19 * sym.d) if keys[i] != key], int
    )
    if not len(near):
        return 0.0, c, 0, None
    aligned, angle = sym.aligned(U[near], A)
    dr = (np.linalg.norm(v[near] - C, axis=1) / sym.d) ** 2
    weight = (
        np.exp(-0.5 * (dr / 0.071**2 + angle / 0.24**2)) * p[near] / (p[near] + 0.071)
    )
    used = set()
    indices = []
    for ix in np.argsort(-weight, kind="stable"):
        if weight[ix] < 0.035:
            break
        camera = keys[near[ix]]
        if camera in used:
            continue
        used.add(camera)
        indices.append(ix)
    if not indices:
        return 0.0, c, 0, None
    w = weight[indices]
    w /= max(0.0001, w.sum())
    r0 = project_rotation(np.einsum("i,ijk->jk", w, aligned[indices]))
    c0 = w @ v[near[indices]]
    total = weight[indices].sum()
    return min(1.0, np.log1p(total) / 2.3), c, len(indices), (E @ r0, E @ c0 + B)


def recover(group, frames, models):
    """Restore corroborated single-frame hypotheses dropped during joint fusion."""
    cameras = {}
    raw = {}
    bank = {}
    for i, m in group.items():
        inverse = np.linalg.inv(m)
        cameras[i] = inverse[:3, :3], inverse[:3, 3]
        raw[i] = [(p["obj_id"], p["score"], p["R"], p["t"]) for p in frames[i]["poses"]]
        for o, *_ in raw[i]:
            if o in bank:
                continue
            mesh, info = models[o]
            meta = dict(info)
            for k, start, size in zip("xyz", mesh.bounds[0], mesh.extents):
                meta["min_" + k] = start
                meta["size_" + k] = size
            bank[o] = Symmetry(meta)
    db = corroborate(raw, cameras, bank)
    restored = 0
    for i in group:
        rows = frames[i].get("scene_poses")
        if rows is None:
            continue
        for item in raw[i]:
            o, q, a, b = item
            if q < 0.009:
                continue
            sym = bank[o]
            support, center, n, correct = prior(item, i, db, cameras, bank)
            if not n:
                continue
            score = q * (0.22 + 0.91 * support)
            same = rival = 0
            for r in rows:
                k = r["obj_id"]
                mid = bank[k].mid
                dist = (
                    np.linalg.norm(np.reshape(r["R"], (3, 3)) @ mid + r["t"] - center)
                    / sym.d
                )
                if k == o and dist < 0.18:
                    same = max(same, r["score"])
                if k != o and dist < 0.19:
                    rival = max(rival, r["score"])
            if rival > 0.055:
                score *= np.clip((score + 0.08) / (rival + 0.08), 0.12, 1.0)
            if same > 0.10 or same > 0.63 * score:
                continue
            if same:
                score *= 0.51
            if score < 0.0045:
                continue
            if n >= 3 and support > 0.20:
                A = np.reshape(a, (3, 3))
                wt = 0.55 * support
                A = project_rotation(A + wt * (correct[0] - A))
                a = A.ravel().tolist()
                b = (center + wt * (correct[1] - center) - A @ sym.mid).tolist()
            if b[2] > 0:
                rows.append(
                    dict(
                        obj_id=o,
                        score=float(score),
                        R=a,
                        t=b,
                        evidence=dict(origin="recovered", support_views=n),
                    )
                )
                restored += 1
        rows.sort(key=lambda p: -p["score"])
    return restored
