"""Multicamera CAD contour registration. Compile once per process in a private directory."""

from pathlib import Path
import ctypes as ct
import tempfile, subprocess, os
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def _library():
    with tempfile.TemporaryDirectory(prefix="autopose-") as tmp:
        lib = Path(tmp) / "lines.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("lines.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        SO = ct.CDLL(str(lib))
    P = ct.c_void_p
    SO.fit.argtypes = [
        ct.c_int,
        ct.c_int,
        P,
        P,
        P,
        P,
        P,
        ct.c_double,
        P,
        ct.c_int,
        P,
        ct.c_int,
        ct.c_double,
        P,
    ]
    SO.fit.restype = None
    return SO


def evaluate(obs, mesh, rot, center, radius):
    xyz, faces, mid, d = mesh
    z = np.zeros((len(obs), 53), np.float64)
    for v, (image, K, E, B) in enumerate(obs):
        q = np.ascontiguousarray(E @ rot)
        c = E @ center + B
        _library().fit(
            *image.shape,
            image.ctypes.data,
            K.ctypes.data,
            E.ctypes.data,
            q.ctypes.data,
            c.ctypes.data,
            d,
            xyz.ctypes.data,
            len(xyz),
            faces.ctypes.data,
            len(faces),
            radius,
            z[v].ctypes.data,
        )
    return z


def proposal(obs, row, mesh, adjust):
    o, q, R, T = row
    xyz, faces, mid, d = mesh
    A = np.asarray(R, dtype=float).reshape(3, 3)
    center = np.asarray(T, dtype=float) + A @ mid
    before = evaluate(obs, mesh, A, center, 1.0)

    def support(z):
        live = z[:, 50] > 60
        score = z[:, 49]
        quality = (
            np.sort(score)[-2:].mean() * 0.70
            + (live * score).sum() / max(1, live.sum()) * 0.30
        )
        return float(quality)

    val = support(before)
    base = (o, q * np.exp(np.clip(4.25 * (val - 0.22), -1.0, 1.3)), R, T)
    if not adjust or val < 0.095 or np.count_nonzero(before[:, 49] > 0.05) < 2:
        return base, base, False
    z = before
    B = A
    C = center
    for step in range(3):
        w = np.clip((z[:, 49] - 0.02) / 0.22, 0, 1) * np.clip(z[:, 51] / 22.0, 0, 1)
        H = (z[:, :49] * w[:, None]).sum(0).reshape(7, 7)
        J = H[:6, :6]
        prior = np.diag([1.0, 1.0, 1.0, 2.1, 2.1, 2.1]) * (0.00052 * J.trace() + 1.0)
        inc = np.linalg.solve(J + prior, H[:6, 6])
        inc *= 0.88 / max(
            1, np.linalg.norm(inc[:3]) / 0.02, np.linalg.norm(inc[3:]) / 0.012
        )
        B = Rotation.from_rotvec(inc[:3]).as_matrix() @ B
        C = C + inc[3:] * d
        z = evaluate(obs, mesh, B, C, 1.0)
    delta = z[:, 49] - before[:, 49]
    v = support(z)
    if (
        v - val > 0.009
        and np.sum(delta > 0.005) >= 2
        and delta[0] > -0.025
        and np.linalg.norm(C - center) < 0.022 * d
    ):
        return (
            base,
            (
                o,
                base[1] * np.exp(min(0.24, 2.1 * (v - val))),
                B.ravel().tolist(),
                (C - B @ mid).tolist(),
            ),
            True,
        )
    return base, base, False


def polish(views, models, poses):
    if len(views) < 2 or not poses:
        return poses, 0
    obs = []
    for view in views:
        inv = np.linalg.inv(view.view_to_ref)
        gray = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
        obs.append(
            (
                gray,
                np.ascontiguousarray(view.K, dtype=np.float64),
                np.ascontiguousarray(inv[:3, :3], dtype=np.float64),
                inv[:3, 3],
            )
        )
    meshes = {}
    moved = 0
    result = []
    for j, p in enumerate(sorted(poses, key=lambda r: -r["score"])):
        o = p["obj_id"]
        if o not in meshes:
            mesh, meta = models[o]
            mid = mesh.bounds.mean(0)
            xyz = np.ascontiguousarray(mesh.vertices - mid, dtype=np.float64)
            faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or faces.ndim != 2
                or faces.shape[1] != 3
                or not np.isfinite(xyz).all()
                or faces.min() < 0
                or faces.max() >= len(xyz)
            ):
                raise ValueError("Invalid triangle mesh")
            meshes[o] = xyz, faces, mid, float(meta["diameter"])
        _, (_, score, R, t), changed = proposal(
            obs, (o, p["score"], p["R"], p["t"]), meshes[o], j < 32
        )
        moved += int(changed)
        result.append(
            dict(
                p,
                score=float(score),
                R=R,
                t=t,
                evidence=dict(p["evidence"], edge_update=bool(changed)),
            )
        )
    return result, moved
