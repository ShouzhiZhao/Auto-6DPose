"""Robust bundle adjustment of pose correspondences in diameter-normalized units."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
from .graph import Links, anchor, mv, initial
from .anchors import EYE, project
from .edges import fit
from .static_gate import check_motion


def tracks(frames, idx, R, t, edges):
    """Each world landmark can consume at most one detection per frame."""
    sizes = np.array([f.n if i in idx else 0 for i, f in enumerate(frames)])
    start = np.cumsum(sizes) - sizes
    cams = np.repeat(np.arange(len(frames)), sizes)
    local = np.concatenate([np.arange(frames[i].n) for i in idx])
    x = np.concatenate([frames[i].p for i in idx])
    d = np.concatenate([frames[i].d for i in idx])
    X = mv(R[cams].transpose(0, 2, 1), x - t[cams])
    links = Links(len(cams))
    seen = [{int(k)} for k in cams]
    trust = np.zeros(len(cams))
    for weight, e in edges:
        for u, v in e.ids:
            a = start[e.i] + u
            b = start[e.j] + v
            if np.linalg.norm(X[a] - X[b]) > 0.18 * d[a]:
                continue
            i = links.get(a)
            j = links.get(b)
            if i != j:
                if not seen[i].isdisjoint(seen[j]):
                    continue
                if len(seen[i]) < len(seen[j]):
                    i, j = j, i
                seen[i].update(seen[j])
                links.join(i, j)
            trust[a] += weight
            trust[b] += weight
    ids = np.array([links.get(i) for i in range(len(cams))])
    keep = np.bincount(ids)[ids] >= 2
    _, k = np.unique(ids[keep], return_inverse=True)
    return cams[keep], local[keep], k, trust[keep]


class Bundle:
    def __init__(self, frames, cad, samples, R, t):
        self.c, self.l, self.k, confidence = samples

        def gather(field):
            return np.array(
                [getattr(frames[i], field)[j] for i, j in zip(self.c, self.l)]
            )

        self.o = gather("oid")
        self.x = gather("p")
        self.rot = gather("R")
        self.d = gather("d")
        self.q = gather("q")
        self.high = gather("high")
        self.count = int(self.k.max()) + 1
        self.maps = [np.flatnonzero(self.k == k) for k in range(self.count)]
        self.oid = np.array([self.o[ids[0]] for ids in self.maps])
        if not (self.oid[self.k] == self.o).all():
            raise ValueError("Inconsistent CAD identifiers across matched landmarks")
        self.cmd = {int(j): np.flatnonzero(self.c == j) for j in np.unique(self.c)}
        self.base = self.q**2 * (0.45 + 0.55 * confidence / (confidence + 2.0))
        self.groups = [(np.flatnonzero(self.o == o), cad[o]) for o in np.unique(self.o)]
        ref = [m[np.argmax(self.base[m])] for m in self.maps]
        rot = R[self.c].transpose(0, 2, 1)
        self.Q = (rot @ self.rot)[ref]
        self.P = mv(rot, self.x - t[self.c])[ref]
        self.axis = np.zeros_like(self.x)
        self.flip = np.zeros(len(self.x), bool)
        for m, s in self.groups:
            if s.axis is not None:
                self.axis[m] = s.axis
                self.flip[m] = s.flip
        self.axial = np.linalg.norm(self.axis, axis=1) > 0.5
        self.target = mv(self.rot, self.axis)

    def update_residual(self, R, t):
        inv = R[self.c].transpose(0, 2, 1)
        self.U = inv @ self.rot
        self.Y = mv(inv, self.x - t[self.c])
        Q = self.Q[self.k]
        aligned = self.U.copy()
        for m, s in self.groups:
            if s.axis is not None or len(s.sym) <= 1:
                continue
            options = self.U[m, None] @ s.sym[None]
            score = np.einsum("nhij,nij->nh", options, Q[m])
            aligned[m] = options[np.arange(len(m)), score.argmax(1)]
        M = (R[self.c] @ aligned) @ Q.transpose(0, 2, 1)
        error = 0.048 * ((aligned - Q) ** 2).sum((1, 2))
        if self.axial.any():
            m = self.axial
            world_axis = mv(Q[m], self.axis[m])
            observed = mv(self.U[m], self.axis[m])
            sign = np.where(
                self.flip[m] & ((world_axis * observed).sum(1) < 0), -1.0, 1.0
            )
            observed *= sign[:, None]
            error[m] = 0.096 * ((world_axis - observed) ** 2).sum(1)
            # An axial landmark constrains two rotational directions only.
            M[m] = (
                2
                * (self.target[m] * sign[:, None])[:, :, None]
                * world_axis[:, None, :]
            )
            aligned[m] = 2 * observed[:, :, None] * self.axis[m, None, :]
        self.e2 = error + ((self.Y - self.P[self.k]) ** 2).sum(1) / self.d**2
        self.aligned = aligned
        self.moments = M

    def landmarks(self, w):
        den = np.bincount(self.k, weights=w, minlength=self.count)

        def avg(a):
            y = np.zeros((self.count, *a.shape[1:]))
            shape = (slice(None),) + (None,) * (a.ndim - 1)
            np.add.at(y, self.k, a * w[shape])
            return y / np.maximum(den[shape], 1.0e-15)

        use = den > 0
        self.P[use] = avg(self.Y)[use]
        rotation = avg(self.aligned)
        # Explicitly retain the free axial twist. No camera is constrained by it.
        self.Q[use] = project(rotation[use] + 1e-6 * self.Q[use])

    def optimize(self, R, t, steps=16):
        self.update_residual(R, t)
        initial = float(np.median(np.sqrt(self.e2)))
        for iteration in range(steps):
            scale = 0.095 if iteration < 4 else 0.054
            w = self.base / (1.0 + self.e2 / scale**2)
            if iteration >= 6:
                w *= self.e2 < 0.15**2
            self.landmarks(w)
            self.update_residual(R, t)
            P = self.P[self.k]
            for j, ids in self.cmd.items():
                if np.count_nonzero(w[ids]) < 2:
                    continue
                R[j], t[j] = fit(
                    P[ids], self.x[ids], self.moments[ids], self.d[ids], w[ids]
                )
            self.update_residual(R, t)
        return initial

    def independent(self, ids):
        # Reject geometrically singular rigs such as only coaxial round parts.
        if len(ids) < 2:
            return False
        X = self.P[self.k[ids]]
        d = self.d[ids]
        Y = (X - X.mean(0)) / d[:, None]
        if np.linalg.norm(Y, axis=1).max() < 0.19:
            return False
        H = Y.T @ Y
        m = self.axial[ids]
        H += 0.048 * (len(ids) - m.sum()) * EYE
        if m.any():
            axes = mv(self.Q[self.k[ids[m]]], self.axis[ids[m]])
            H += 0.096 * axes.T @ axes
        ev = np.linalg.eigvalsh(H)
        return ev[0] + ev[1] > 0.018

    def split(self, edges):
        feasible = self.e2 < 0.126**2
        # Peel unsupported frame and landmark vertices to convergence.
        while True:
            count = np.bincount(self.k[feasible], minlength=self.count)
            new = feasible & (count[self.k] >= 2)
            for i, m in self.cmd.items():
                ids = m[new[m]]
                if not self.independent(ids):
                    new[m] = False
                    continue
                if not self.high[ids].any() or np.median(self.e2[ids]) > 0.084**2:
                    new[m] = False
            if np.array_equal(new, feasible):
                break
            feasible = new
        uses = {k: set(self.k[m[feasible[m]]]) for k, m in self.cmd.items()}
        accepted = []
        for q, e in edges:
            common = uses.get(e.i, set()) & uses.get(e.j, set())
            if len(common) < 2:
                continue
            accepted.append((q, e))
        return accepted, feasible


def solve(scene, frames, edges, cad):
    from .graph import components

    out = []
    for idx, ref, R, t, graph in initial(frames, edges):
        samples = tracks(frames, idx, R, t, graph)
        if len(samples[0]) < 4:
            continue
        bundle = Bundle(frames, cad, samples, R, t)
        before = bundle.optimize(R, t)
        consistent = check_motion(frames, R, t, graph)
        if len(consistent) < len(graph):
            if not consistent:
                continue
            samples = tracks(frames, idx, R, t, consistent)
            if len(samples[0]) < 4:
                continue
            bundle = Bundle(frames, cad, samples, R, t)
            before = bundle.optimize(R, t)
        supported, feasible = bundle.split(consistent)
        for block, root, _, _, valid in components(len(frames), supported):
            if len(block) < 2 or (len(block) == 2 and len(valid[0][1].ids) < 3):
                continue
            # Gauge fixing keeps each world's first reliable camera at identity.
            r = R.copy()
            u = t.copy()
            anchor(r, u, block, root)
            ids = np.flatnonzero(feasible & np.isin(bundle.c, block))
            count = np.bincount(bundle.k[ids], minlength=bundle.count)
            ids = ids[count[bundle.k[ids]] >= 2]
            nodes = []
            tracks_used = set()
            degrees = defaultdict(int)
            for _, e in valid:
                degrees[e.i] += 1
                degrees[e.j] += 1
            for a in block:
                m = ids[bundle.c[ids] == a]
                if len(m) < 2:
                    break
                tracks_used.update(bundle.k[m])
                err = float(np.sqrt(np.mean(bundle.e2[m])))
                strength = (0.42 + 0.58 * (1 - np.exp(-(len(m) - 1) / 2.8))) * (
                    0.68 + 0.32 * min(1.0, degrees[a] / 4)
                )
                quality = float(
                    np.clip(
                        strength
                        * np.exp(-0.5 * (err / 0.105) ** 2)
                        * (0.78 + 0.22 * np.mean(bundle.q[m])),
                        0.05,
                        1.0,
                    )
                )
                nodes.append(
                    dict(
                        im=frames[a].im,
                        Rcw=r[a].tolist(),
                        tcw=u[a].tolist(),
                        reliability=quality,
                        support=len(m),
                        degree=degrees[a],
                        rms_d=err,
                    )
                )
            if len(nodes) != len(block):
                continue
            landmarks = []
            for k in sorted(tracks_used):
                Q = R[root] @ bundle.Q[k]
                center = R[root] @ bundle.P[k] + t[root]
                origin = center - Q @ cad[bundle.oid[k]].center
                hits = ids[bundle.k[ids] == k]
                landmarks.append(
                    dict(
                        oid=int(bundle.oid[k]),
                        Rwo=Q.tolist(),
                        two=origin.tolist(),
                        observations=[
                            [
                                frames[bundle.c[v]].im,
                                int(frames[bundle.c[v]].rows[bundle.l[v]]),
                            ]
                            for v in hits
                        ],
                    )
                )
            out.append(
                dict(
                    scene=scene,
                    root_im=frames[root].im,
                    frames=nodes,
                    objects=landmarks,
                    links=len(valid),
                    initial_median_d=before,
                    median_d=float(np.median(np.sqrt(bundle.e2[ids]))),
                )
            )
    return sorted(out, key=lambda b: b["frames"][0]["im"])
