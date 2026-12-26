"""Compare competing CAD volumes only on pixels that can distinguish their shapes."""

from .surface import SIDE, project, raster
from collections import defaultdict
import numpy as np
import torch


class Compare:
    def __init__(self, bank):
        self.bank = bank

    def __call__(self, x, images):
        ids = x["labels"]
        conf = x["conflict"]
        n = len(ids)
        gap = np.zeros((n, n))
        ok = x["accepted"]
        use = ok[:, None] & ok[None, :] & (conf > 0.11) & (ids[:, None] != ids[None, :])
        i, j = np.where(np.tril(use, -1))
        if not len(i):
            return gap
        K = self.bank.tensor([a for a, b in images])
        depth = self.bank.tensor(np.stack([b for a, b in images]))
        R = self.bank.tensor(x["R"])
        t = self.bank.tensor(x["t"])
        c = self.bank.tensor(x["mid"])
        pts = (R @ c[:, None, :, None])[..., 0] + t
        d = self.bank.tensor(x["diam"])
        axis = torch.arange(SIDE, device=depth.device)
        grid = (
            torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).flatten(0, 1)
            - (SIDE - 1) * 0.5
        )
        for a, b in zip(i, j):
            score = x["score"][[a, b]]
            if min(score.max(1)) < 0.04:
                continue
            center = 0.5 * (pts[a] + pts[b])
            span = (
                1.45
                * K[:, 0, 0]
                * torch.maximum(d[a], d[b])
                / center[:, 2].clamp_min(1)
            )
            z = (K @ center[..., None])[..., 0]
            mid = z[:, :2] / z[:, 2:].clamp_min(1)
            kc = K.clone()
            kc[:, :2, :] *= (SIDE / span)[:, None, None]
            kc[:, :2, 2] += (SIDE - 1) * 0.5 - mid * (SIDE / span)[:, None]
            uv = mid[:, None] + grid[None] * (span / SIDE)[:, None, None]
            v, u = uv.round().long().unbind(-1)
            _, h, w = depth.shape
            ok = (u >= 0) & (u < h) & (v >= 0) & (v < w)
            measured = depth[
                axis.new_tensor(list(range(len(K))))[:, None],
                u.clamp(0, h - 1),
                v.clamp(0, w - 1),
            ]
            ok &= measured > 10

            def zbuf(k):
                xyz, f, _ = self.bank.get(ids[k])
                step = max(1, 3500000 // max(len(xyz), len(f)))
                return torch.cat(
                    [
                        raster(
                            project(
                                xyz,
                                R[k, l : l + step],
                                t[k, l : l + step],
                                kc[l : l + step],
                            ),
                            f,
                            SIDE,
                        )[0].flatten(1)
                        for l in range(0, len(K), step)
                    ]
                )

            z1, z2 = zbuf(a), zbuf(b)
            sigma = (
                0.6 + 0.00155 * center[:, 2] + 0.003 * torch.minimum(d[a], d[b])
            ).clamp(0.8, 5.5)[:, None]

            def terms(z):
                r = (measured - z) / sigma
                return (1 / (1 + (r / 1.6) ** 2) - ((r - 1.9) / 3).clamp(0, 1)) * (
                    z > 0
                )

            common = (z1 > 0) & (z2 > 0)
            either = (z1 > 0) | (z2 > 0)
            # An unrelated, nearer occluder reveals nothing about either candidate.
            visible = (
                ok
                & either
                & (
                    measured + 3.0 * sigma
                    >= torch.where(common, torch.minimum(z1, z2), torch.maximum(z1, z2))
                )
            )
            delta = terms(z1) - terms(z2)
            weights = visible * (((z1 - z2).abs() / sigma - 0.8) / 2.8).clamp(0, 1)
            f = (weights * delta).sum(1) / (weights.sum(1) + 45)
            weight = weights.sum(1).sqrt()
            contrast = float((weight * f).sum() / (weight.sum() + 6))
            gap[a, b] = contrast
            gap[b, a] = -contrast
        return gap


def decide(x, raw, infos):
    score = x["score"]
    gap = x["advantage"]
    N = len(score)
    k = x["labels"]
    C = x["mid"]
    R = x["R"]
    t = x["t"]
    diam = x["diam"]
    conflict = x["conflict"]
    others = conflict > 0.115
    weighted = score.mean(1)
    strongest = np.where(others, weighted[None], -1).argmax(1)
    advantage = gap[np.arange(N), strongest] * others.any(1)
    mult = np.exp(np.clip(3.5 * advantage, -2.0, 2.0))
    world = score * mult[:, None]
    allow = x["accepted"].copy()
    peaks = world.mean(1)
    loc = t + (R @ C[:, None, :, None])[..., 0]
    stats = defaultdict(int)
    results = {}
    for j, key in enumerate(x["keys"]):
        q = world[:, j] * allow
        if np.sum(q > 0.055) < 2:
            continue
        accepted = []
        extras = []
        alt = {}
        for i in np.argsort(-q, kind="stable"):
            if q[i] < 0.001:
                continue
            cross = [r for r in accepted if conflict[i, r] > 0.115]
            if not cross:
                accepted.append(i)
                continue
            if any(k[r] == k[i] for r in cross):
                continue
            # Do not hard-delete another CAD with near-tied evidence at this site.
            first = cross[0]
            r = q[i] / max(1.0e-8, q[first])
            v = min(1.0, peaks[i] / max(1.0e-8, peaks[first]))
            if r < 0.15 and v < 0.16:
                continue
            if first in alt and alt[first] >= 2:
                continue
            alt[first] = alt.get(first, 0) + 1
            extras.append((i, (0.18 + 0.56 * r**0.5) * q[i]))
        if len(accepted) < 2:
            continue
        ii = np.asarray(accepted)
        z = np.clip((q[ii].sum() - 0.2) / 0.68, 0, 1)
        if z < 0.05:
            continue
        output = [
            (int(k[i]), float(w), R[i, j].ravel().tolist(), t[i, j].tolist())
            for i, w in ([(i, q[i]) for i in ii] + extras)
        ]
        for oid, s, a, b in raw[key]:
            if s < 1.0e-5:
                continue
            m = infos[str(oid)]
            c = np.array([m["min_" + u] + m["size_" + u] / 2 for u in "xyz"])
            p = np.reshape(a, (3, 3)) @ c + b
            dist = np.linalg.norm(loc[ii, j] - p, axis=1) / np.minimum(
                diam[ii], m["diameter"]
            )
            matched = ii[(dist < 0.19) & (k[ii] == oid) & (q[ii] > 0.022)]
            if len(matched):
                i = matched[0]
                if s > max(0.24, 2.5 * q[i]) and x["values"][i, j, 1] > 0.14:
                    output.append((oid, 0.60 * s, a, b))
                continue
            scale = 0.14 + 0.32 * (1 - z)
            if np.any((dist < 0.21) & (q[ii] > 0.13)):
                scale *= 0.12
            elif s > 0.36:
                scale = max(scale, 0.33)
            output.append((oid, s * scale, a, b))
        results[key] = sorted(output, key=lambda a: -a[1])[:100]
        stats["joined"] += 1
        stats["world_rows"] += len(ii)
        stats["rival_rows"] += len(extras)
    return results, dict(stats)
