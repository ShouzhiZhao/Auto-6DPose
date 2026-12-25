"""Pairwise camera registration from independent, same-model pose observations."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from .anchors import project


@dataclass
class Edge:
    i: int
    j: int
    R: np.ndarray
    t: np.ndarray
    ids: np.ndarray
    strength: float
    error: float
    ambiguity: float
    coverage: float


def fit(x, y, rotations, d, w):
    """Weighted absolute orientation with model-scale orientation moments."""
    q = w / (d * d)
    q = q / q.sum()
    a = q @ x
    b = q @ y
    H = (y - b).T @ ((x - a) * q[:, None])
    H += np.einsum("n,nij->ij", 0.048 * q * d * d, rotations)
    R = project(H)
    return R, b - R @ a


def turn(axis, x):
    a = x - (axis * x).sum(1, keepdims=True) * axis
    n = np.linalg.norm(a, axis=1)
    a /= np.maximum(n[:, None], 1e-12)
    return np.stack([a, np.cross(axis, a), axis], 2), n


class Evidence:
    def __init__(self, a, b, ia, ib, cad):
        self.a = a
        self.b = b
        self.i = ia
        self.j = ib
        self.x = a.p[ia]
        self.y = b.p[ib]
        self.d = a.d[ia]
        self.w = np.sqrt(a.q[ia] * b.q[ib])
        self.strong = a.high[ia] & b.high[ib]
        self.axial = np.array([cad[o].axis is not None for o in a.oid[ia]])
        self.f = np.flatnonzero(~self.axial)
        self.c = np.flatnonzero(self.axial)
        if len(self.f):
            groups = [cad[o].sym for o in a.oid[ia[self.f]]]
            self.starts = np.cumsum([0] + [len(g) for g in groups])
            self.members = self.f.repeat(np.diff(self.starts))
            self.D = (
                b.R[ib[self.members]]
                @ np.concatenate(groups)
                @ a.R[ia[self.members]].transpose(0, 2, 1)
            )
        if len(self.c):
            shapes = [cad[o] for o in a.oid[ia[self.c]]]
            self.flip = np.array([s.flip for s in shapes])
            axis = np.stack([s.axis for s in shapes])
            self.ua = np.einsum("nij,nj->ni", a.R[ia[self.c]], axis)
            self.ub = np.einsum("nij,nj->ni", b.R[ib[self.c]], axis)

    def hypotheses(self):
        H = []
        src = []
        if len(self.f):
            H.append(self.D)
            src.append(self.members)
        # A continuous axis alone leaves yaw unobservable. Use a *different*
        # physical centre to resolve that degree of freedom before scoring.
        if len(self.c):
            for sign in (1.0, -1.0):
                ca, J = np.nonzero(
                    (self.i[self.c, None] != self.i[None])
                    & (self.j[self.c, None] != self.j[None])
                    & ((sign > 0) | self.flip[:, None])
                )
                if not len(ca):
                    continue
                I = self.c[ca]
                pa = self.x[J] - self.x[I]
                pb = self.y[J] - self.y[I]
                aa = self.ua[ca]
                ab = sign * self.ub[ca]
                da = np.linalg.norm(pa, axis=1)
                db = np.linalg.norm(pb, axis=1)
                mis = np.abs(da - db) + 0.6 * np.abs((pa * aa - pb * ab).sum(1))
                good = mis < 0.22 * (self.d[I] + self.d[J])
                if not good.any():
                    continue
                k = np.flatnonzero(good)
                if len(k) > 128:
                    rate = mis[k] / (self.d[I[k]] + self.d[J[k]]) - 0.07 * (
                        self.w[I[k]] + self.w[J[k]]
                    )
                    k = k[np.argsort(rate, kind="stable")[:128]]
                A, Aq = turn(aa[k], pa[k])
                B, Bq = turn(ab[k], pb[k])
                ok = np.minimum(Aq, Bq) > 0.18 * self.d[I[k]]
                H.append(B[ok] @ A[ok].transpose(0, 2, 1))
                src.append(I[k[ok]])
        if not H:
            return None
        R = np.concatenate(H)
        k = np.concatenate(src)
        if not len(k):
            return None
        return R, self.y[k] - np.einsum("nij,nj->ni", R, self.x[k])

    def errors(self, R, t):
        residual = np.einsum("hij,nj->hni", R, self.x) + t[:, None, :] - self.y
        e2 = np.einsum("hni,hni->hn", residual, residual) / self.d**2
        if len(self.f):
            corr = R.reshape(-1, 9) @ self.D.reshape(-1, 9).T
            e2[:, self.f] += 0.096 * np.maximum(
                0, 3.0 - np.maximum.reduceat(corr, self.starts[:-1], axis=1)
            )
        if len(self.c):
            corr = np.einsum("hij,ki,kj->hk", R, self.ub, self.ua)
            e2[:, self.c] += 0.192 * (
                1 - np.minimum(1.0, np.where(self.flip, abs(corr), corr))
            )
        return np.maximum(e2, 0)

    def moments(self, R, k):
        out = np.zeros((len(self.i), 3, 3))
        if len(self.f):
            c = self.D.reshape(-1, 9) @ R.ravel()
            chosen = np.flatnonzero(
                c
                == np.repeat(
                    np.maximum.reduceat(c, self.starts[:-1]), np.diff(self.starts)
                )
            )
            first = np.searchsorted(chosen, self.starts[:-1])
            out[self.f] = self.D[chosen[first]]
        if len(self.c):
            b = self.ub.copy()
            switch = self.flip & ((self.ua @ R.T * b).sum(1) < 0)
            b[switch] *= -1
            out[self.c] = 2 * b[:, :, None] * self.ua[:, None, :]
        return out[k]

    def assign(self, s):
        candidates = np.flatnonzero(s > 0)
        if len(candidates) < 2:
            return candidates
        if len(np.unique(self.i[candidates])) == len(candidates) and len(
            np.unique(self.j[candidates])
        ) == len(candidates):
            return candidates
        # Hungarian assignment maximizes the sum of independent agreement
        # weights and leaves zero-cost dummy pairings out of the solution.
        m = np.zeros((self.a.n, self.b.n))
        m[self.i, self.j] = s
        i, j = linear_sum_assignment(m, maximize=True)
        mask = np.zeros(m.shape, bool)
        mask[i, j] = True
        return np.flatnonzero((s > 0) & mask[self.i, self.j])


def register(i, j, a, b, cad):
    if a.n < 2 or b.n < 2 or not a.high.any() or not b.high.any():
        return None
    ia, ib = np.nonzero(a.oid[:, None] == b.oid[None])
    if len(ia) < 2 or len(np.unique(ia)) < 2 or len(np.unique(ib)) < 2:
        return None
    counts = np.minimum(
        np.bincount(a.oid[a.high], minlength=1 + max(a.oid.max(), b.oid.max())),
        np.bincount(b.oid[b.high], minlength=1 + max(a.oid.max(), b.oid.max())),
    )
    common = int(counts.sum())
    if common < 1:
        return None
    e = Evidence(a, b, ia, ib, cad)
    seeds = e.hypotheses()
    if seeds is None:
        return None
    R, t = seeds
    cost = e.errors(R, t)
    value = (cost < 0.18**2) * (0.3 + e.w) / (1 + cost / 0.115**2)
    ok = np.flatnonzero((value > 0).sum(1) >= 2)
    if len(ok) == 0:
        return None
    indices = np.argsort(-value.sum(1)[ok], kind="stable")
    # Score independent solutions and retain a runner-up for ambiguity rejection.
    choices = []
    for h in ok[indices]:
        if choices and value[h].sum() < 0.64 * choices[0][0]:
            break
        if any(
            np.sum((R[h] - R[p]) ** 2) < 0.06
            and np.linalg.norm(R[h] @ e.x[0] + t[h] - R[p] @ e.x[0] - t[p])
            < 0.11 * e.d[0]
            for _, p, _ in choices
        ):
            continue
        k = e.assign(value[h])
        if len(k) < 2:
            continue
        choices.append((value[h, k].sum(), h, k))
        if len(choices) >= 5:
            break
    solutions = []
    for _, h, k in choices:
        U, p = R[h], t[h]
        dist = cost[h]
        for it in range(3):
            w = e.w[k] ** 2 / (1 + dist[k] / 0.086**2)
            U, p = fit(e.x[k], e.y[k], e.moments(U, k), e.d[k], w)
            dist = e.errors(U[None], p[None])[0]
            s = (dist < 0.15**2) * (0.25 + e.w) / (1 + dist / 0.105**2)
            k = e.assign(s)
            if len(k) < 2:
                break
        n = len(k)
        if n < 2:
            continue
        strong = int(e.strong[k].sum())
        if strong < max(1, min(2, common)) or strong < 0.57 * common:
            continue
        rms = float(np.sqrt(np.average(dist[k], weights=e.w[k])))
        if rms > 0.098:
            continue
        if n == 2:
            if strong < 2 or rms > 0.07 or e.w[k].mean() < 0.57:
                continue
            if np.linalg.norm(e.x[k[0]] - e.x[k[1]]) < 0.30 * e.d[k].sum():
                continue
            if a.oid[ia[k[0]]] == a.oid[ia[k[1]]] and rms > 0.052:
                continue
        score = float(s[k].sum())
        solutions.append((score, U, p, k, rms, strong / max(common, 1)))
    if not solutions:
        return None
    solutions.sort(key=lambda v: -v[0])
    score, U, p, k, rms, coverage = solutions[0]
    alt = max(
        (
            z[0]
            for z in solutions[1:]
            if np.linalg.norm(z[1] - U) > 0.3
            or np.linalg.norm((z[1] - U) @ e.x[k].mean(0) + z[2] - p)
            > 0.16 * np.median(e.d[k])
        ),
        default=0.0,
    )
    if alt > 0.91 * score:
        return None
    strength = (
        score
        * (1 - 0.65 * alt / score)
        * min(1.0, 0.35 + coverage)
        / (1 + (rms / 0.08) ** 2)
    )
    return Edge(
        i,
        j,
        U,
        p,
        np.column_stack((ia[k], ib[k])),
        float(strength),
        rms,
        alt / score,
        coverage,
    )
