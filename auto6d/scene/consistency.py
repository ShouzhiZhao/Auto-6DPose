"""Use symmetry-aware colour matches to vote for the best rotation at each physical site."""

from collections import defaultdict
import numpy as np
from .tracks import Symmetry, project_rotation


def corroborate(x, raw, info):
    labels = x["labels"]
    n, v = x["votes"].shape
    R = x["R"].copy()
    C = x["C"].copy()
    data = defaultdict(list)
    for j, key in enumerate(x["keys"]):
        for o, p, a, b in raw[key]:
            if p > 0.06:
                data[o].append((j, p, a, b))
    votes = np.zeros((n, v))
    change = np.zeros(n)
    for o, records in data.items():
        sym = Symmetry(info[str(o)])
        js, P, A, B = map(np.asarray, zip(*records))
        P = P / (P + 0.36)
        A = A.reshape(-1, 3, 3)
        centers = A @ sym.mid + B
        for i in np.flatnonzero(labels == o):
            rel = R[i, js]
            c = C[i, js]
            ray = centers * (c[:, 2:] / centers[:, 2:])
            lateral = np.linalg.norm(ray - c, axis=1) / sym.d
            dz = np.abs(centers[:, 2] - c[:, 2]) / sym.d
            k = np.flatnonzero((lateral < 0.108) & (dz < 0.28))
            if not len(k):
                continue
            Q, angle = sym.aligned(rel[k].transpose(0, 2, 1) @ A[k], np.eye(3))
            z = P[k] * np.exp(
                -0.5
                * ((lateral[k] / 0.039) ** 2 + (dz[k] / 0.124) ** 2 + angle / 0.255**2)
            )
            order = np.argsort(-z, kind="stable")
            index = order[np.unique(js[k[order]], return_index=True)[1]]
            votes[i, js[k[index]]] = z[index]
            wt = z[index] ** 1.55 * np.exp(-angle[index] / 0.18**2)
            if wt.sum() < 1.18:
                continue
            rot = project_rotation(np.einsum("n,nij->ij", wt, Q[index]) / wt.sum())
            gain = 0.46 * np.clip(wt.sum() / 4.0, 0.27, 1.0)
            R[i] = R[i] @ project_rotation(np.eye(3) + gain * (rot - np.eye(3)))
            change[i] = np.linalg.norm(rot - np.eye(3)) * gain
    return dict(
        x,
        R=R,
        t=C - (R @ x["mid"][:, None, :, None])[..., 0],
        evidence=votes,
        correction=change,
    )
