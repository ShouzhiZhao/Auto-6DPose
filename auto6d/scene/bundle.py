"""Joint camera and object fitting to monocular centre directions and apparent distances."""

from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from .tracks import cluster, Symmetry


def cross(v):
    q = np.zeros(v.shape + (3,))
    x, y, z = np.moveaxis(v, -1, 0)
    q[..., 0, 1] = -z
    q[..., 0, 2] = y
    q[..., 1, 2] = -x
    q[..., 1, 0] = z
    q[..., 2, 0] = -y
    q[..., 2, 1] = x
    return q


def normal(p):
    return (p / (p + 0.38)) ** 1.15


def init(c, raw, info):
    cams = [(np.asarray(q["Rcw"]), np.asarray(q["tcw"])) for q in c["frames"]]
    keys = [(c["scene"], q["im"]) for q in c["frames"]]
    frames = [
        [(o, normal(q), r, t) for o, q, r, t in raw[k] if q > 0.023] for k in keys
    ]
    tracks = cluster(frames, cams, info)
    tracks = [
        m
        for m in tracks
        if m.support > 0.12
        and m.votes.max() > 0.17
        and m.count >= max(2, int(len(keys) * 0.038))
    ]
    return keys, cams, frames, tracks[:70]


def votes(rig, frames, info):
    n, v = rig.N, rig.V
    observed = np.zeros((n, v, 3))
    prob = np.zeros((n, v))
    tags = defaultdict(list)
    for j, rows in enumerate(frames):
        for oid, q, R, t in rows:
            tags[oid].append((j, q, R, t))
    for o, items in tags.items():
        ids = np.flatnonzero(rig.labels == o)
        if not len(ids):
            continue
        sym = Symmetry(info[str(o)])
        js, q, R, t = map(np.asarray, zip(*items))
        R = R.reshape(-1, 3, 3)
        W = rig.E[js].transpose(0, 2, 1) @ R
        center = R @ sym.mid + t
        world = np.einsum(
            "nij,nj->ni", rig.E[js].transpose(0, 2, 1), center - rig.B[js]
        )
        for i in ids:
            _, angle = sym.aligned(W, rig.R[i])
            dif = (world - rig.C[i]) / sym.d
            dist = (dif**2).sum(1) + 0.062 * angle
            scores = q * np.exp(-np.minimum(35, dist / (2 * 0.103**2)))
            order = np.argsort(-scores, kind="stable")
            sel = order[np.unique(js[order], return_index=True)[1]]
            observed[i, js[sel]] = center[sel]
            prob[i, js[sel]] = scores[sel]
    return observed, prob


class Rig:
    def __init__(self, c, tracks, cams, frames, info):
        self.N = len(tracks)
        self.fixed = False
        self.V = len(cams)
        self.labels = np.array([m.oid for m in tracks])
        self.R = np.stack([m.R for m in tracks])
        self.C = np.stack([m.c for m in tracks])
        self.E, self.B = map(np.stack, zip(*cams))
        self.mid = np.stack([m.mid for m in tracks])
        self.d = np.array([m.d for m in tracks])
        self.reliability = np.array([q["reliability"] for q in c["frames"]])
        self.center = np.median(self.C[:12], axis=0)
        self.scale = np.median(self.d)
        self.obs, self.prob = votes(self, frames, info)
        sep = np.linalg.norm(self.C[:, None] - self.C[None], axis=-1) / np.minimum(
            self.d[:, None], self.d[None]
        )
        self.anchors = ~np.tril(sep < 0.28, -1).any(1)
        self.good = np.ones(self.N)
        self.pose_prior = self.prob.sum(1)

    def projected(self):
        R = self.E[None] @ self.R[:, None]
        C = self.C @ self.E.transpose(0, 2, 1)
        C = C.transpose(1, 0, 2) + self.B[None]
        return R, C - (R @ self.mid[:, None, :, None])[..., 0], C

    def centers(self, eps):
        R, t, C = self.projected()
        d = self.d[:, None, None]
        y = self.obs
        sight = y / np.maximum(1, y[..., 2:])
        aim = sight * C[..., 2:]
        # Scale a depth residual by the uncertainty of the apparent projected radius.
        err = (aim - C) / d
        axial = (y[..., 2:] - C[..., 2:]) / d
        p = (self.prob**1.45) * self.reliability
        p *= 1 / (1 + ((err**2).sum(-1) / eps**2) + (axial[..., 0] / 0.143) ** 2)
        J = np.tile(np.eye(3), (self.N, self.V, 1, 1))
        J[..., :2, 2] = -sight[..., :2]
        J[..., 2, 2] = 0.155
        v = err.copy()
        v[..., 2:] = axial * 0.155
        J = np.concatenate([np.zeros_like(J), J, v[..., None]], axis=-1)
        return (J.swapaxes(-1, -2) @ J) * p[..., None, None]

    def update(self, M, slow=False):
        # Local motion per observation = rotated object twist + shared camera twist.
        n, v = self.N, self.V
        d = self.d
        O = np.zeros((v, 6, 6))
        O[:, :3, :3] = O[:, 3:, 3:] = self.E
        A = np.tile(np.eye(6), (n, v, 1, 1))
        r = (self.C - self.center) @ self.E.transpose(0, 2, 1)
        A[:, :, 3:, :3] = -cross(r.transpose(1, 0, 2)) / d[:, None, None, None]
        A[:, :, 3:, 3:] *= self.scale / d[:, None, None, None]
        H, g = M[:, :, :6, :6], M[:, :, :6, 6:]
        z = H @ O[None]
        w = H @ A
        z1 = O.transpose(0, 2, 1)[None]
        a1 = A.swapaxes(-1, -2)
        weight = self.anchors.astype(float)
        wv = weight[:, None, None, None]
        h_obj = (z1 @ z).sum(1)
        b_obj = (z1 @ g).sum(1)
        h_cam = ((a1 @ w) * wv).sum(0)
        b_cam = ((a1 @ g) * wv).sum(0)
        cross_term = (z1 @ w) * wv
        # Untrusted competing modes can move in their own coordinate frame but
        # cannot move cameras. Reinsert camera updates before their local solve.
        damp = 0.00045 if slow else 0.00012
        h_obj += (
            np.diag([0.9, 0.9, 0.9, 1.0, 1.0, 1.0])[None]
            * (damp + 0.00035 * np.trace(h_obj, axis1=-2, axis2=-1))[:, None, None]
        )
        h_cam += (
            np.diag([3.0, 3.0, 3.0, 1.0, 1.0, 1.0])[None]
            * (damp + 0.00032 * np.trace(h_cam, axis1=-2, axis2=-1))[:, None, None]
        )
        # Eliminate all object blocks to jointly solve the camera correction.
        inv = np.linalg.inv(h_obj)
        h = np.zeros((v, 6, v, 6))
        h[np.arange(v), :, np.arange(v)] = h_cam
        f = (cross_term.transpose(0, 2, 1, 3)).reshape(n, 6, 6 * v)
        ft = (f.transpose(0, 2, 1)).transpose(1, 0, 2).reshape(v * 6, n * 6)
        q = ft @ (inv @ f).reshape(n * 6, v * 6)
        y = ft @ (inv @ b_obj).reshape(n * 6)
        cam = (
            np.zeros((v, 6))
            if self.fixed
            else np.linalg.solve(
                h.reshape(6 * v, 6 * v) - q, b_cam.ravel() - y
            ).reshape(v, 6)
        )
        delta = (inv @ (b_obj - (z1 @ w @ cam[None, :, :, None]).sum(1)))[..., 0]
        gain = 0.83 if slow else 0.92
        self.R, self.C = self.move(self.R, self.C, delta, d, 0.04, 0.026, gain)
        self.E, ctr = self.move(
            self.E,
            self.B + self.E @ self.center,
            cam,
            np.full(v, self.scale),
            0.034,
            0.047,
            gain,
        )
        self.B = ctr - self.E @ self.center

    def move(self, R, C, delta, scale, a, b, gain):
        factor = gain / np.maximum.reduce(
            [
                np.ones(len(C)),
                np.linalg.norm(delta[:, :3], axis=1) / a,
                np.linalg.norm(delta[:, 3:], axis=1) / b,
            ]
        )
        u = delta * factor[:, None]
        return (
            Rotation.from_rotvec(u[:, :3]).as_matrix() @ R,
            C + u[:, 3:] * scale[:, None],
        )
