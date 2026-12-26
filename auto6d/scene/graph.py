"""Cycle checks, anchored maximum spanning forest and robust camera averaging."""

from collections import defaultdict
import numpy as np
from .anchors import EYE, project


def mv(A, b):
    return np.einsum("...ij,...j->...i", A, b)


class Links:
    def __init__(self, n):
        self.parent = list(range(n))

    def get(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        i = self.get(i)
        j = self.get(j)
        if i == j:
            return False
        self.parent[j] = i
        return True


def certify(frames, edges):
    # Sparse temporal support usually signals changing arrangements. In that
    # case, refuse to bridge large changes on just a subset of repeated parts.
    degree = np.zeros(len(frames), int)
    for e in edges:
        degree[e.i] += 1
        degree[e.j] += 1

    def strong(e):
        if max(degree[e.i], degree[e.j]) >= 12:
            return True
        a, b = frames[e.i], frames[e.j]
        larger = max(a.high.sum(), b.high.sum())
        if len(e.ids) < 0.65 * larger or e.error > 0.05:
            return False
        if len(e.ids) < 0.85 * larger and e.error > 0.032:
            return False
        if len(e.ids) == 2 and (e.j - e.i > 3 or e.error > 0.038):
            return False
        if e.j - e.i > 6 and (len(e.ids) < 4 or e.error > 0.025):
            return False
        return True

    edges = [e for e in edges if strong(e)]
    n = len(frames)
    r = np.zeros((n, n, 3, 3))
    t = np.zeros((n, n, 3))
    has = np.zeros((n, n), bool)
    for e in edges:
        i, j = e.i, e.j
        has[i, j] = has[j, i] = True
        r[i, j] = e.R
        r[j, i] = e.R.T
        t[i, j] = e.t
        t[j, i] = -e.R.T @ e.t
    # Only trust neighbouring camera loops which close near the object cloud.
    centres = [np.median(f.p, axis=0) if f.n else np.zeros(3) for f in frames]
    scale = [np.median(f.d) if f.n else 1.0 for f in frames]
    deg = has.sum(1)
    passed = []
    for e in edges:
        i, j = e.i, e.j
        common = np.flatnonzero(has[i] & has[j])
        if len(common):
            A = r[common, j] @ r[i, common]
            B = mv(r[common, j], t[i, common]) + t[common, j]
            dR = A - e.R
            err = np.linalg.norm(dR @ centres[i] + B - e.t, axis=1) / scale[i]
            angle = np.linalg.norm(dR, axis=(1, 2))
            agree = int(((err < 0.16) & (angle < 0.26)).sum())
            ratio = agree / len(common)
            if agree == 0 or ratio < 0.4:
                continue
            if agree == 1 and len(e.ids) == 2 and e.error > 0.051:
                continue
            score = (
                e.strength * (0.55 + 0.45 * ratio) * (0.75 + 0.25 * min(1.0, agree / 4))
            )
        else:
            if min(deg[i], deg[j]) >= 3:
                continue
            if j - i > 8 or e.error > 0.062 or e.ambiguity > 0.6:
                continue
            if len(e.ids) < 3 or e.error > 0.052 or e.coverage < 0.65:
                continue
            score = 0.42 * e.strength
        passed.append((score, e))
    return sorted(passed, key=lambda y: -y[0])


def components(n, ranked):
    links = Links(n)
    tree = defaultdict(list)
    groups = defaultdict(list)
    quality = np.zeros(n)
    for q, e in ranked:
        i, j = e.i, e.j
        quality[i] += q
        quality[j] += q
        if links.join(i, j):
            tree[i].append((j, e.R, e.t))
            tree[j].append((i, e.R.T, -e.R.T @ e.t))
    for z in ranked:
        groups[links.get(z[1].i)].append(z)
    for root, edges in groups.items():
        indices = sorted({k for _, e in edges for k in (e.i, e.j)})
        ref = max(indices, key=lambda i: quality[i])
        R = np.tile(EYE, (n, 1, 1))
        t = np.zeros((n, 3))
        pending = [(ref, -1)]
        while pending:
            u, parent = pending.pop()
            for v, M, b in tree[u]:
                if v == parent:
                    continue
                R[v] = M @ R[u]
                t[v] = M @ t[u] + b
                pending.append((v, u))
        yield indices, ref, R, t, edges


def anchor(R, t, idx, ref):
    R[idx] = R[idx] @ R[ref].T
    t[idx] -= R[idx] @ t[ref]
    R[ref] = EYE
    t[ref] = 0


def average(frames, idx, ref, R, t, edges):
    weights = np.array([q for q, e in edges])
    u = np.array([e.i for _, e in edges])
    v = np.array([e.j for _, e in edges])
    A = np.stack([e.R for _, e in edges])
    B = np.stack([e.t for _, e in edges])
    B = np.concatenate([B, -mv(A.transpose(0, 2, 1), B)])
    A = np.concatenate([A, A.transpose(0, 2, 1)])
    u, v = np.r_[u, v], np.r_[v, u]
    cen = np.zeros_like(t)
    cen[idx] = np.array([np.median(frames[i].p, axis=0) for i in idx])
    scale = np.ones(len(t))
    scale[idx] = np.array([np.median(frames[i].d) for i in idx])
    base = np.tile(weights, 2)

    def mean(values, w, den):
        z = np.zeros((len(t), *values.shape[1:]))
        broad = (slice(None),) + ((None,) * (z.ndim - 1))
        np.add.at(z, v, values * w[broad])
        return z[idx] / den[idx][broad]

    for step in range(12):
        P = A @ R[u]
        Q = mv(A, t[u]) + B
        old = mv(R.transpose(0, 2, 1), cen - t)
        pred = mv(P.transpose(0, 2, 1), cen[v] - Q)
        err = ((pred - old[v]) ** 2).sum(1) / scale[v] ** 2 + 0.043 * (
            (P - R[v]) ** 2
        ).sum((1, 2))
        w = base / (1 + err / (0.10 if step < 4 else 0.055) ** 2)
        den = np.bincount(v, weights=w, minlength=len(t))
        R[idx] = project(0.25 * R[idx] + 0.75 * mean(P, w, den))
        center = 0.25 * old[idx] + 0.75 * mean(pred, w, den)
        t[idx] = cen[idx] - mv(R[idx], center)
        anchor(R, t, idx, ref)


def initial(frames, edges):
    passed = certify(frames, edges)
    for idx, ref, R, t, group in components(len(frames), passed):
        average(frames, idx, ref, R, t, group)
        yield idx, ref, R, t, group
