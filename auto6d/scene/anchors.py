"""Symmetry-aware landmarks for camera registration."""

from dataclasses import dataclass
import numpy as np

EYE = np.eye(3)


def project(M):
    """Nearest proper rotation, including for a batch of matrices."""
    u, _, v = np.linalg.svd(M)
    s = np.where(np.linalg.det(u @ v) < 0, -1.0, 1.0)
    u[..., 2] *= s[..., None]
    return u @ v


@dataclass
class Shape:
    diameter: float
    extent: np.ndarray
    center: np.ndarray
    sym: np.ndarray
    axis: np.ndarray | None
    flip: bool


def shape(info):
    """Shift each origin to a fixed point of its right-action symmetry group."""
    a = np.array([info["size_" + k] for k in "xyz"])
    c = np.array([info["min_" + k] for k in "xyz"]) + 0.5 * a
    sym = np.array(
        [np.eye(4)]
        + [np.array(t).reshape(4, 4) for t in info.get("symmetries_discrete", [])]
    )
    ro = project(sym[:, :3, :3])
    lhs = list(EYE - ro)
    rhs = list(sym[:, :3, 3])
    axis = None
    for s in info.get("symmetries_continuous", []):
        if axis is not None:
            raise ValueError("More than one independent symmetry axis")
        axis = np.array(s["axis"], float)
        axis /= np.linalg.norm(axis)
        plane = EYE - np.outer(axis, axis)
        lhs.append(plane)
        rhs.append(plane @ s["offset"])
    A = np.concatenate(lhs)
    b = np.concatenate(rhs)
    c = c + np.linalg.lstsq(A, b - A @ c, rcond=1e-4)[0]
    if (
        np.linalg.norm((A @ c - b).reshape(-1, 3), axis=1).max()
        > 0.002 * info["diameter"]
    ):
        raise ValueError("Inconsistent CAD symmetry origins")
    flip = axis is not None and np.any((ro @ axis) @ axis < -0.999)
    return Shape(float(info["diameter"]), a, c, ro, axis, bool(flip))


@dataclass
class Frame:
    im: int
    oid: np.ndarray
    p: np.ndarray
    R: np.ndarray
    d: np.ndarray
    q: np.ndarray
    high: np.ndarray
    rows: np.ndarray

    @property
    def n(self):
        return len(self.oid)


def frame(im, raw, cad):
    """Replicas of a single physical proposal must not calibrate each other."""
    idx = np.argsort(-raw[:, 3], kind="stable")
    best = raw[idx[0], 3]
    idx = idx[raw[idx, 3] >= max(0.20, 0.34 * best)]
    idx = idx[:48]
    data = raw[idx]
    ids = data[:, 2].astype(int)
    rot = project(data[:, 4:13].reshape(-1, 3, 3))
    diam = np.array([cad[i].diameter for i in ids])
    center = np.array([cad[i].center for i in ids]).reshape(-1, 3)
    xyz = data[:, 13:16] + (rot @ center[..., None])[..., 0]
    axes = np.array([cad[i].extent for i in ids]).reshape(-1, 3)
    keep = []
    for j, (p, o) in enumerate(zip(xyz, ids)):
        if not np.isfinite(p).all() or p[2] <= 0:
            continue
        if keep:
            u = p - xyz[keep]
            r = np.linalg.norm(u, axis=1)
            u /= np.maximum(r, 1e-9)[:, None]
            # A conservative line-of-centres overlap check, also across CAD IDs.
            r0 = np.linalg.norm((u @ rot[j]) * axes[j], axis=1)
            r1 = np.linalg.norm(
                np.einsum("ij,ijk->ik", u, rot[keep]) * axes[keep], axis=1
            )
            threshold = np.maximum(
                0.2 * (r0 + r1),
                np.where(ids[keep] == o, 0.245, 0.155)
                * np.minimum(diam[j], diam[keep]),
            )
            if (r < threshold).any():
                continue
        keep.append(j)
    s = data[keep, 3]
    q = 0.68 * s + 0.32 * s / max(best, 0.20)
    return Frame(
        int(im),
        ids[keep],
        xyz[keep],
        rot[keep],
        diam[keep],
        q,
        (s >= max(0.32, 0.5 * best)),
        idx[keep],
    )
