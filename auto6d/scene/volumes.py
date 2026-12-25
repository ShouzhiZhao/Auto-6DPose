"""Visibility, surface samples and volume conflicts on an in-memory mesh catalog."""

import numpy as np
import torch
from pose6d.v11f_render import raster


class Surfaces:
    def __init__(self, assets, device):
        self.dev = device
        self.assets = assets
        self.loaded = {}

    def get(self, o):
        if o not in self.loaded:
            m, info = self.assets.models[o]
            xyz = torch.as_tensor(
                np.array(m.vertices), device=self.dev, dtype=torch.float32
            )
            tri = torch.as_tensor(np.array(m.faces), device=self.dev, dtype=torch.int32)
            normal = torch.as_tensor(
                np.array(m.face_normals), device=self.dev, dtype=torch.float32
            )
            self.loaded[o] = (xyz, tri, normal)
        return self.loaded[o]

    def tensor(self, x):
        return torch.as_tensor(np.asarray(x), device=self.dev, dtype=torch.float32)


class Volumes:
    def __init__(self, bank):
        self.bank = bank
        self.cache = {}

    def get(self, oid):
        if oid in self.cache:
            return self.cache[oid]
        xyz, faces, fn = self.bank.get(oid)
        lo = xyz.amin(0)
        span = xyz.amax(0) - lo
        step = span.max() / 30
        start = lo - step
        y = (xyz - start) / step
        occ = np.ones((32, 32, 32), dtype=bool)
        for k in range(3):
            # Intersect the front and back envelopes along the three CAD axes.
            a = y[:, [(k + 1) % 3, (k + 2) % 3, k]]
            v = torch.stack([a, a]).contiguous()
            v[0, :, 2] += 100
            v[1, :, 2] = 132 - v[1, :, 2]
            b = raster(v, faces, 32)[0].cpu().numpy()
            axis = np.arange(32)[:, None, None]
            m = (
                (axis >= b[0] - 100 - 0.5)
                & (axis <= 132 - b[1] + 0.5)
                & (b[0] > 0)
                & (b[1] > 0)
            )
            occ &= m.transpose(np.argsort([k, (k + 2) % 3, (k + 1) % 3]))
        start = start.cpu().numpy()
        step = float(step)
        points = np.column_stack(np.where(occ)) * step + start
        self.cache[oid] = start, step, occ, points
        return self.cache[oid]

    def conflicts(self, tracks):
        n = len(tracks)
        out = np.zeros((n, n))
        center = np.stack([m.c for m in tracks])
        d = np.array([m.d for m in tracks])
        dist = np.linalg.norm(center[:, None] - center, axis=-1)
        for i, j in zip(*np.where(np.tril(dist < 0.57 * (d[:, None] + d), -1))):
            l, r = tracks[i], tracks[j]
            if l.oid == r.oid and dist[i, j] < 0.20 * l.d:
                out[i, j] = out[j, i] = 1
                continue
            if l.d > r.d:
                l, r = r, l
            a = self.get(l.oid)
            b = self.get(r.oid)
            x = a[3]
            if min(len(x), len(b[3])) < 8:
                continue
            local = ((x @ l.R.T + l.t() - r.t()) @ r.R - b[0]) / b[1]
            pix = np.rint(local).astype(int)
            yes = ((pix >= 0) & (pix < 32)).all(1)
            overlap = b[2][tuple(pix[yes].T)].sum() * a[1] ** 3
            total = len(x) * a[1] ** 3 + len(b[3]) * b[1] ** 3
            out[i, j] = out[j, i] = overlap / max(1e-10, total - overlap)
        return out
