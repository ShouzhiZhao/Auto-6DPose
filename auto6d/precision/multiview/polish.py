"""Combine frame-local RGB-D pose residuals with the rigid group estimate."""

from collections import defaultdict
import numpy as np
from auto6d.scene.tracks import Symmetry, project_rotation


def evidence(obs, bank, r):
    from auto6d import depth

    n = len(r["labels"])
    v = len(r["keys"])
    fields = np.zeros((n, v, 15))
    fields[:, :, :9] = r["R"].reshape(n, v, 9)
    fields[:, :, 9:12] = r["t"]
    for j, (K, z) in enumerate(obs):
        ids = np.flatnonzero(
            r["accepted"] & (r["score"][:, j] > 0.012) & (r["values"][:, j, 0] > 0.10)
        )
        if not len(ids):
            continue
        sample = [
            dict(
                R=r["R"][i, j].flatten().tolist(),
                t=r["t"][i, j].tolist(),
                oid=int(r["labels"][i]),
            )
            for i in ids
        ]
        mesh = {
            o: (*bank.get(o), bank.tensor(r["mid"][i]), float(r["diam"][i]))
            for i in ids
            for o in (int(r["labels"][i]),)
        }
        values = depth.refine([(K, np.eye(4), bank.tensor(z))], sample, mesh, bank.dev)
        for i, x in zip(ids, values, strict=True):
            fields[i, j, :9] = np.asarray(x["R"]).ravel()
            fields[i, j, 9:12] = x["t"]
            fields[i, j, 12:] = [x["step"], x["evidence"], x["gain"]]
    return fields


def interpolate(r, inputs, info):
    R, t, C, d = r["R"].copy(), r["t"].copy(), r["mid"], r["diam"]
    labels = r["labels"]
    fields = r["adjust"]
    for j, key in enumerate(r["keys"]):
        candidates = defaultdict(list)
        for o, p, a, b in inputs[key]:
            if p > 0.095:
                candidates[o].append((p, a, b))
        for i in np.flatnonzero(r["accepted"] & (r["score"][:, j] > 0.001)):
            center = R[i, j] @ C[i] + t[i, j]
            best = 0.0
            dr = np.zeros((3, 3))
            dc = np.zeros(3)
            if candidates[labels[i]]:
                Q, A, B = map(np.asarray, zip(*candidates[labels[i]]))
                A = A.reshape(-1, 3, 3)
                mid = A @ C[i] + B
                aligned, ang = Symmetry(info[str(labels[i])]).aligned(A, R[i, j])
                distance = np.linalg.norm(mid - center, axis=1) / d[i]
                rank = Q * np.exp(-0.5 * ((distance / 0.041) ** 2 + ang / 0.20**2))
                k = int(rank.argmax())
                if distance[k] < 0.08 and ang[k] < 0.29**2:
                    best = rank[k]
                    dr = aligned[k] - R[i, j]
                    dc = mid[k] - center
            fit = fields[i, j]
            corr = fit[:9].reshape(3, 3)
            rho = (
                0.55
                * np.clip(fit[13] / 0.58, 0.0, 1.0)
                * np.clip(fit[14] / 0.036, 0.0, 1.0)
            )
            amount = 0.39 * best
            final = project_rotation(R[i, j] + amount * dr + rho * (corr - R[i, j]))
            shift = center + amount * dc + rho * ((corr @ C[i] + fit[9:12]) - center)
            R[i, j] = final
            t[i, j] = shift - final @ C[i]
    return dict(r, R=R, t=t)
