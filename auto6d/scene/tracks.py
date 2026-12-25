"""Group rigid hypotheses with symmetry-aware per-camera voting, in millimetres."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict


def project_rotation(R):
    u, _, v = np.linalg.svd(R)
    u[..., :, 2] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def axes_cross(a):
    x, y, z = a
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class Symmetry:
    def __init__(self, info):
        self.d = float(info["diameter"])
        self.mid = np.array([info["min_" + k] + info["size_" + k] / 2 for k in "xyz"])
        s = np.stack(
            [
                np.eye(4),
                *(
                    np.asarray(r).reshape(4, 4)
                    for r in info.get("symmetries_discrete", [])
                ),
            ]
        )
        self.R = project_rotation(s[:, :3, :3])
        self.mid = (self.R @ self.mid + s[:, :3, 3]).mean(0)
        self.axis = None
        if info.get("symmetries_continuous"):
            rec = info["symmetries_continuous"][0]
            a = np.array(rec["axis"], float)
            a /= np.linalg.norm(a)
            self.axis = a
            self.K = axes_cross(a)
            center = np.asarray(rec["offset"])
            self.mid = center + a * ((self.mid - center) @ a)

    def aligned(self, candidates, reference):
        """Equivalent rotations nearest a reference, including twist about a continuous axis."""
        m = candidates[:, None] @ self.R[None]
        if self.axis is not None:
            A = np.outer(self.axis, self.axis)
            U = np.eye(3) - A
            d = m.transpose(0, 1, 3, 2) @ reference
            # Maximize the trace after a twist; no discretization of the free angle.
            x = (d * U).sum((-1, -2))
            y = (d * self.K).sum((-1, -2))
            angle = np.arctan2(y, x)[:, :, None, None]
            m = m @ (A + np.cos(angle) * U + np.sin(angle) * self.K)
        sim = (m * reference).sum((-1, -2))
        ind = sim.argmax(1)
        sel = np.arange(len(ind))
        rr = m[sel, ind]
        return rr, np.maximum(0, 3.0 - sim[sel, ind])


@dataclass
class Track:
    oid: int
    R: np.ndarray
    c: np.ndarray
    d: float
    mid: np.ndarray
    votes: np.ndarray
    spread: float
    count: int

    def t(self):
        return self.c - self.R @ self.mid

    @property
    def support(self):
        return float(np.sum(self.votes**1.35) * np.exp(-2.0 * self.spread))


def unique(v, q):
    order = np.argsort(-q, kind="stable")
    return order[np.unique(v[order], return_index=True)[1]]


def modes(oid, S, raw, n):
    view = np.array([x[0] for x in raw])
    rot = np.stack([r[1] for r in raw])
    c = np.stack([r[2] for r in raw]) + rot @ S.mid
    confidence = np.array([r[3] for r in raw])
    if len(set(view)) < 2:
        return []
    coord = c / S.d
    tree = cKDTree(coord)
    candidates = []
    consumed = np.zeros(len(c), bool)
    for i in np.argsort(-confidence, kind="stable"):
        if consumed[i]:
            continue
        indices = np.asarray(tree.query_ball_point(coord[i], 0.18), int)
        if len(indices) < 2 or np.all(view[indices] == view[i]):
            continue
        aligned, angle = S.aligned(rot[indices], rot[i])
        dp = ((coord[indices] - coord[i]) ** 2).sum(-1)
        dist = dp + 0.064 * angle
        consumed[indices[dist < 0.065**2]] = True
        scores = confidence[indices] * np.exp(-np.minimum(100, dist / (2 * 0.083**2)))
        selected = unique(view[indices], scores)
        if len(selected) < 2 or np.count_nonzero(scores[selected] > 0.043) < 2:
            continue
        rank = np.sum(scores[selected] ** 1.35)
        candidates.append((rank, i))
    tracks = []
    for _, i in sorted(candidates, reverse=True):
        if any(
            np.linalg.norm(coord[i] - m.c / S.d) < 0.085
            and S.aligned(rot[i : i + 1], m.R)[1][0] < 0.21
            for m in tracks
        ):
            continue
        R, C = rot[i], coord[i]
        for radius in (0.11, 0.07, 0.045, 0.034):
            ids = np.asarray(tree.query_ball_point(C, 0.19), int)
            aligned, angle = S.aligned(rot[ids], R)
            d2 = ((coord[ids] - C) ** 2).sum(-1) + 0.064 * angle
            prob = confidence[ids] * np.exp(-np.minimum(150, d2 / (2 * radius**2)))
            jj = unique(view[ids], prob)
            w = prob[jj] ** 1.45
            w /= max(w.sum(), 1e-15)
            C = w @ coord[ids[jj]]
            R = project_rotation(np.einsum("n,nij->ij", w, aligned[jj]))
        aligned, angle = S.aligned(rot[ids], R)
        d2 = ((coord[ids] - C) ** 2).sum(-1) + 0.064 * angle
        obs = confidence[ids] * np.exp(-np.minimum(100, d2 / (2 * 0.086**2)))
        obs[d2 > 0.168**2] = 0
        votes = np.zeros(n)
        np.maximum.at(votes, view[ids], obs)
        count = int((votes > 0.055).sum())
        if count < 2:
            continue
        spread = float(np.sqrt(np.average(d2, weights=obs**2)))
        m = Track(oid, R, C * S.d, S.d, S.mid, votes, spread, count)
        if not any(
            np.linalg.norm(m.c - q.c) < 0.105 * S.d
            and S.aligned(R[None], q.R)[1][0] < 0.35
            for q in tracks
        ):
            tracks.append(m)
    return sorted(tracks, key=lambda t: -t.support)


def cluster(frames, cams, info):
    per = defaultdict(list)
    n = len(cams)
    for k, (rows, (r, t)) in enumerate(zip(frames, cams, strict=True)):
        for oid, q, a, b in sorted(rows, key=lambda p: -p[1])[:100]:
            if q < 0.014:
                continue
            R = r.T @ np.array(a).reshape(3, 3)
            T = r.T @ (b - t)
            per[oid].append((k, R, T, min(1.0, q)))
    result = []
    for oid, data in per.items():
        s = Symmetry(info[str(oid)])
        result += modes(oid, s, data, n)
    return sorted(result, key=lambda m: -m.support)[:96]
