"""Depth measurements and robust camera / object normal equations in millimetres."""

from collections import defaultdict
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pose6d.rendering import raster, project
from ...scene.bundle import cross

SIDE = 104


class Geometry:
    def __init__(self, bank, frames, tracks, cams):
        self.bank = bank
        cpu = np.asarray
        self.N, self.V = len(tracks), len(frames)
        self.K = bank.tensor([k for k, z in frames])
        self.depth = bank.tensor(np.stack([z for k, z in frames]))
        self.diameter = cpu([q.d for q in tracks])
        self.mid = cpu([q.mid for q in tracks])
        self.votes = cpu([q.votes for q in tracks])
        self.C = cpu([q.c for q in tracks])
        self.R = cpu([q.R for q in tracks])
        self.E = cpu([c[0] for c in cams])
        self.B = cpu([c[1] for c in cams])
        self.center = np.median(self.C[: min(12, self.N)], 0)
        self.by = defaultdict(list)
        for k, item in enumerate(tracks):
            self.by[item.oid].append(k)
        idx = torch.arange(SIDE, device=bank.dev, dtype=torch.float32)
        self.points = torch.stack(torch.meshgrid(idx, idx, indexing="xy"), -1).reshape(
            1, -1, 2
        )
        self.edges = self.points - (SIDE - 1) * 0.5
        self.history = []

    def measure(self, need=True):
        N, V = self.N, self.V
        dev = self.bank.dev
        result = torch.zeros(
            (N * V, 6 + (49 if need else 0)), device=dev, dtype=torch.float32
        )
        rr, cc, dd, aa, e, b = [
            self.bank.tensor(x)
            for x in (self.R, self.C, self.diameter, self.mid, self.E, self.B)
        ]
        for oid, items in self.by.items():
            xyz, tri, normals = self.bank.get(oid)
            step = min(128, max(1, 3200000 // max(len(xyz), len(tri))))
            ids = torch.tensor(items, device=dev)
            block = (ids[:, None] * V + torch.arange(V, device=dev)[None]).flatten()
            for f in block.split(step):
                i, j = f // V, f % V
                R = e[j] @ rr[i]
                C = (e[j] @ cc[i, :, None])[..., 0] + b[j]
                t = C - (R @ aa[i, :, None])[..., 0]
                K = self.K[j]
                d = dd[i, None]
                z0 = C[:, 2:3]
                L = (K @ C[:, :, None])[..., 0]
                midpoint = L[:, :2] / z0.clamp_min(1)
                span = (
                    1.28
                    * K[:, :2, :2].diagonal(dim1=-2, dim2=-1).amax(1, keepdim=True)
                    * d
                    / z0.clamp_min(1)
                ).clamp(min=22, max=5500)
                scale = span / SIDE
                kc = K.clone()
                kc[:, :2, :] /= scale[..., None]
                kc[:, :2, 2] += (SIDE - 1) * 0.5 - midpoint / scale
                zm, face = raster(project(xyz, R, t, kc), tri, SIDE)
                z = zm.flatten(1)
                uv = midpoint[:, None, :] + self.edges * scale[:, None, :]
                x, y = uv.round().long().unbind(-1)
                _, h, w = self.depth.shape
                onscreen = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                obs = self.depth[j[:, None], y.clamp(0, h - 1), x.clamp(0, w - 1)]
                surf = (z > 0) & (z0 > 0.44 * d)
                valid = onscreen & surf & (obs > 10)
                resid = obs - z
                # Distance-dependent depth tolerance plus sub-pixel silhouette error.
                sigma = (0.65 + 0.00115 * z0 + 0.004 * d).clamp(0.85, 5.5)
                tol = (3.0 * sigma + 0.008 * d).clamp(4, 19)
                seen = valid & (resid >= -tol)
                contact = valid & (resid.abs() < tol)
                mass = surf.sum(1).float().clamp_min(1)
                known = valid.sum(1) / mass
                matched = contact.sum(1) / mass
                free = (valid & (resid >= tol)).sum(1) / mass
                sharp = (valid / (1 + (resid / (sigma * 1.4)) ** 2)).sum(1) / mass
                exposed = seen.sum(1) / mass
                frac = (onscreen & surf).sum(1) / mass
                result[f, :6] = torch.stack(
                    [matched, free, sharp, known, exposed, frac], -1
                )
                if need:
                    # Each camera/instance pair contributes a bounded 6x6 normal equation.
                    normal = normals[face.flatten(1).clamp_min(0).long()] @ R.mT
                    rayxy = (uv - K[:, None, :2, 2]) / K[:, None, :2, :2].diagonal(
                        dim1=-2, dim2=-1
                    )
                    ray = torch.cat([rayxy, torch.ones_like(z[:, :, None])], -1)
                    cost = (normal * ray).sum(-1)
                    target = cost * resid
                    weight = valid * (cost.abs() > 0.17) * (resid.abs() < tol * 1.8)
                    weight = weight / (1 + (target / (sigma * 1.6 + 0.7)) ** 2)
                    omega = torch.linalg.cross(
                        (ray * z[..., None] - C[:, None]) / (d * 0.5)[..., None],
                        normal,
                        dim=-1,
                    )
                    J = torch.cat([omega, normal, target[..., None]], -1)
                    H = J.mT @ (weight[..., None] * J)
                    result[f, 6:] = H.flatten(1) / mass[:, None]
        values = result.cpu().numpy().astype(float).reshape(N, V, -1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite depth alignment residual")
        return values[:, :, :6], values[:, :, 6:].reshape(N, V, 7, 7) if need else None

    def update(self, stage):
        q, M = self.measure()
        match, free, sharp, known, exposed, frac = np.moveaxis(q, 2, 0)
        evidence = (match + 0.4 * sharp) / (exposed + 0.06)
        trust = np.clip((evidence - 0.23) / 0.65, 0, 1) * np.clip(
            (match - 0.03) / 0.21, 0, 1
        )
        trust *= np.exp(-2.5 * free)
        N, V = self.N, self.V
        H = M[:, :, :6, :6]
        g = M[:, :, :6, 6]
        d = self.diameter
        if stage == "objects":
            # World object twist, with a soft prior on the consensus.
            L = np.zeros((V, 6, 6))
            L[:, :3, :3] = L[:, 3:, 3:] = self.E
            a = trust * (0.33 + np.sqrt(self.votes))
            G = np.einsum("vij,mvik,vkl,mv->mjl", L, H, L, a, optimize=True)
            rhs = np.einsum("vij,mvi,mv->mj", L, g, a, optimize=True)
            delta = solve(G, rhs, 0.0045)
            # Clip the angular step in radians and the metric step relative to diameter.
            self.R, self.C = step(
                self.R, self.C, delta, 0.5 * d, 0.027, 0.013 * d, 0.84
            )
        else:
            # Common camera twist about the scene centroid, not optical origin.
            L = np.zeros((N, 6, 6))
            L[:, :3, :3] = np.eye(3)[None] * ((d * 0.5)[:, None, None] / 180.0)
            L[:, 3:, 3:] = np.eye(3)
            off = self.C - self.center
            a = (
                trust
                * np.sqrt(self.votes)
                * np.minimum(1.0, self.votes.sum(1, keepdims=True) / 1.4)
            )
            # Competing CADs at the same site cannot anchor a camera twice.
            dist = np.linalg.norm(off[:, None] - off[None], axis=-1) / np.minimum(
                d[:, None], d[None]
            )
            higher = np.tril(dist < 0.26, -1)
            a[np.any(higher, axis=1)] = 0
            a[:, (a > 0.1).sum(0) < 2] = 0
            maps = np.repeat(L[:, None], V, axis=1)
            maps[:, :, 3:, :3] = (
                -cross(off @ self.E.transpose(0, 2, 1)).transpose(1, 0, 2, 3) / 180.0
            )
            G = np.einsum("mvij,mvik,mvkl,mv->vjl", maps, H, maps, a, optimize=True)
            rhs = np.einsum("mvij,mvi,mv->vj", maps, g, a, optimize=True)
            delta = solve(G, rhs, 0.0055)
            reference = self.E @ self.center + self.B
            self.E, p = step(
                self.E,
                reference,
                delta,
                np.full(V, 180.0),
                0.017,
                np.full(V, 4.0),
                0.83,
            )
            self.B = p - self.E @ self.center
        self.history.append((stage, float(np.mean(match)), float(np.mean(sharp))))

    def projected(self):
        rot = self.E[None] @ self.R[:, None]
        trans = (
            self.E[None]
            @ (self.C - (self.R @ self.mid[..., None])[..., 0])[:, None, :, None]
        )[..., 0] + self.B[None]
        return rot, trans


def solve(h, b, eps):
    damp = eps + 0.008 * np.trace(h, axis1=-2, axis2=-1)
    return np.linalg.solve(h + damp[:, None, None] * np.eye(6), b[..., None])[..., 0]


def step(rot, mid, delta, scale, max_r, max_t, gain):
    angle = delta[:, :3] / scale[:, None]
    t = delta[:, 3:]
    mag = np.maximum(
        np.linalg.norm(angle, axis=1) / max_r, np.linalg.norm(t, axis=1) / max_t
    )
    a = (gain / np.maximum(1, mag))[:, None]
    return Rotation.from_rotvec(a * angle).as_matrix() @ rot, mid + a * t
