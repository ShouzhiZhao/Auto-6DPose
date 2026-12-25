"""Rasterized CAD, exclusive visible-mask matches and RGB contour normal equations."""

import numpy as np
from collections import defaultdict
import torch, cv2
import torch.nn.functional as F
from pose6d.v11f_render import raster, project
from auto6d.edges import _rim


class Pixels:
    def __init__(self, bank, rig, keys):
        self.bank = bank
        self.rig = rig
        self.dev = bank.dev
        self.tensor = bank.tensor
        self.keys = keys
        K, color = zip(*(bank.assets.image(k) for k in keys))
        self.K = bank.tensor(K)
        shade = np.stack([cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in color])
        self.gray = bank.tensor(shade)[:, None] / 255
        self.h, self.w = shade.shape[1:]
        self.res = 3
        self.small = (self.h - 1) // self.res + 1, (self.w - 1) // self.res + 1
        self.masks = [bank.assets.masks(key, self.res) for key in keys]
        self.lut = defaultdict(list)
        for k, o in enumerate(rig.labels):
            self.lut[int(o)].append(k)
        self.V = len(keys)
        self.N = rig.N
        self.D = bank.tensor(rig.d)
        self.signals = np.zeros((self.N, self.V))

    def render(self, R, t, K, size):
        z = torch.zeros((self.N * self.V, size, size), device=self.dev)
        for oid, ids in self.lut.items():
            xyz, faces, _ = self.bank.get(oid)
            bs = min(116, max(1, 3600000 // max(len(xyz), len(faces))))
            idx = (
                torch.tensor(ids, device=self.dev)[:, None] * self.V
                + torch.arange(self.V, device=self.dev)
            ).flatten()
            for f in idx.split(bs):
                i, j = f // self.V, f % self.V
                z[f] = raster(project(xyz, R[i, j], t[i, j], K[i, j]), faces, size)[0]
        return z.reshape(self.N, self.V, size, size)

    def overlap(self, conf):
        rig = self.rig
        R, t, C = map(self.tensor, rig.projected())
        H, W = self.small
        K = self.K.clone()
        K[:, :2, :] /= self.res
        z = self.render(R, t, K.expand(self.N, -1, -1, -1), max(H, W))[
            :, :, :H, :W
        ].contiguous()
        prior = rig.prob.sum(1)
        dedup = []
        for i in np.argsort(-prior):
            if prior[i] < max(0.6, min(1.85, 0.07 * self.V)):
                continue
            if not dedup or conf[i, dedup].max() < 0.105:
                dedup.append(int(i))
        # The Z buffer uses CAD projections only, never observed depth.
        zbuf = torch.full_like(z[0], 1.0e6)
        if dedup:
            allz = z[dedup]
            zbuf = torch.where(allz > 0, allz, 1.0e6).amin(0)
        self.zbuf = zbuf
        vis = torch.zeros_like(z, dtype=torch.bool)
        for i in range(self.N):
            other = [k for k in dedup if k != i and conf[i, k] < 0.11]
            if i in dedup:
                q = zbuf
            elif not other:
                q = torch.full_like(zbuf, 1.0e6)
            else:
                zv = z[other]
                q = torch.where(zv > 0, zv, 1.0e6).amin(0)
            vis[i] = (z[i] > 0) & (z[i] <= q + 0.045 * self.D[i])
        count = vis.sum((-1, -2)).float()
        area = (z > 0).sum((-1, -2)).float()
        ratio = (count / area.clamp_min(1)).cpu().numpy()
        front = self.K[None] @ C[..., None]
        mid = front[..., :2, 0] / front[..., 2, 0, None].clamp_min(1)
        radius = 0.55 * self.K[None, :, 0, 0] * self.D[:, None] / C[..., 2].clamp_min(1)
        a = mid[..., 0]
        b = mid[..., 1]
        tr = (
            torch.minimum(torch.minimum(a, self.w - a), torch.minimum(b, self.h - b))
            / radius.clamp_min(1)
        ).clamp(-1, 1)
        fraction = (0.58 + 0.42 * tr).cpu().numpy()
        size = count.cpu().numpy()
        metrics = np.zeros((self.N, self.V, 4))
        for j, (masks, labels) in enumerate(self.masks):
            if not labels:
                continue
            a = vis[:, j].float().flatten(1)
            b = self.tensor(masks).flatten(1)
            inter = a @ b.T
            ma = a.sum(1)[:, None]
            mb = b.sum(1)[None]
            iou = inter / (ma + mb - inter).clamp_min(1)
            containment = inter / mb.clamp_min(1)
            ov = (0.82 * iou + 0.18 * containment).cpu().numpy()
            k, o, p = map(np.asarray, zip(*labels))
            p = np.clip(p / max(0.075, np.max(p)), 0, 1)
            factor = 0.62 + 0.38 * np.sqrt(p)
            val = ov[:, k] * factor[None]
            ok = rig.labels[:, None] == o[None]
            metrics[:, j, 0] = ov.max(1)
            metrics[:, j, 1] = (val * ok).max(1)
            metrics[:, j, 2] = (val * ~ok).max(1)
            metrics[:, j, 3] = ((ov[:, k] > 0.48) & ok).sum(1)
        return np.concatenate([metrics, np.stack([ratio, fraction, size], -1)], axis=2)

    def edges(self, side, radius, solve=True):
        # Camera-local twists around the CAD centre, translation in units of diameter.
        R, t, C = map(self.tensor, self.rig.projected())
        span = (
            1.24 * self.K[None, :, 0, 0] * self.D[:, None] / C[..., 2].clamp_min(1)
        ).clamp(17, 5000)
        scale = span / side
        uv = self.K[None] @ C[..., None]
        center = uv[..., :2, 0] / uv[..., 2, 0, None].clamp_min(1)
        K = self.K[None].expand(self.N, -1, -1, -1).clone()
        K[:, :, :2, :] /= scale[..., None, None]
        K[:, :, :2, 2] += (side - 1) * 0.5 - center / scale[..., None]
        z = self.render(R, t, K, side).flatten(0, 1)
        shape = (self.N * self.V,)
        eq = torch.zeros(shape + (7, 7), device=self.dev)
        score = torch.zeros(shape, device=self.dev)
        axis = torch.arange(-9, 10, device=self.dev)
        grid_norm = self.tensor([2 / self.w, 2 / self.h])
        for idx in torch.arange(len(z), device=self.dev).split(86):
            i, j = idx // self.V, idx % self.V
            xy, n, d, valid = _rim(z[idx], 320)
            length = self.D[i, None]
            xy = (xy - (side - 1) * 0.5) * scale[i, j, None, None] + center[i, j, None]
            h, w = self.small
            px, py = (xy / self.res).round().long().unbind(-1)
            occluded = (
                self.zbuf[j[:, None], py.clamp(0, h - 1), px.clamp(0, w - 1)]
                + 0.042 * length
                < d
            )
            valid = (
                valid
                & ~occluded
                & (xy[..., 0] > 7)
                & (xy[..., 0] < self.w - 8)
                & (xy[..., 1] > 7)
                & (xy[..., 1] < self.h - 8)
            )
            ds = (span[i, j] / 165).clamp(0.8, 1.55) * radius
            q = (
                xy[:, :, None, :]
                + (axis[None, None, :, None] * n[:, :, None, :])
                * ds[:, None, None, None]
            )
            line = F.grid_sample(
                self.gray[j], (q + 0.5) * grid_norm - 1, align_corners=False
            )[:, 0]
            diff = (line[:, :, 2:] - line[:, :, :-2]).abs()
            shifts = axis[1:-1]
            strength = diff / (0.074 + diff)
            edge = (strength * torch.exp(-0.5 * (shifts / 1.5) ** 2)).amax(2)
            bg = 0.5 * (strength[:, :, :4].amax(2) + strength[:, :, -4:].amax(2))
            score[idx] = ((edge - 0.7 * bg) * valid).sum(1) / valid.sum(1).clamp_min(58)
            if not solve:
                continue
            features = (diff - 0.011).clamp(0, 0.21) / (1 + (shifts / 4.5) ** 2)
            peak, where = features.max(-1, keepdim=True)
            near = (shifts - shifts[where]).abs() <= 1
            second = features.masked_fill(near, 0).amax(-1)
            wt = diff * near
            move = ((wt * shifts).sum(-1) / wt.sum(-1).clamp_min(1e-6)) * ds[:, None]
            confidence = ((peak[..., 0] - 0.84 * second).clamp(0, 0.17) * valid) / (
                1 + (move / 4.5) ** 2
            )
            cam = self.K[j]
            uv0 = (xy - cam[:, None, :2, 2]) / cam[:, None, :2, :2].diagonal(
                dim1=-2, dim2=-1
            )
            ray = torch.cat([uv0, torch.ones_like(d[..., None])], -1)
            rel = (ray * d[..., None] - C[i, j, None]) / length[..., None]
            normal = n @ cam[:, :2]
            normal[..., 2] -= (normal * ray).sum(-1)
            normal *= length[..., None] / d[..., None].clamp_min(1)
            J = torch.cat(
                [torch.linalg.cross(rel, normal), normal, move[..., None]], dim=2
            )
            weight = confidence / (
                confidence.sum(1, keepdim=True).clamp_min(8) * span[i, j, None].square()
            )
            eq[idx] = J.mT @ (J * weight[..., None])
        return score.reshape(self.N, self.V).cpu().numpy(), eq.reshape(
            self.N, self.V, 7, 7
        ).cpu().numpy().astype(float)
