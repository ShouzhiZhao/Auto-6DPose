"""GPU reproduction of v11f_depth_recovery.Surface.refine(explore=False).

Static mesh preprocessing uses the historical SciPy vertex ordering to break
ties at texture seams. No CPU neighbor search or pose update is performed.
One Surface per CAD. Reuse it across batches. Distances are in millimetres,
except for candidate translations and the returned translations in metres.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import torch
import triton
import triton.language as tl


@triton.jit
def _closest(points, live, vertices, result, n, block: tl.constexpr):
    """Exact nearest vertex under the historical strict 32 mm radius."""
    row = tl.program_id(0)
    if tl.load(live + row):
        x = tl.load(points + 3 * row)
        y = tl.load(points + 3 * row + 1)
        z = tl.load(points + 3 * row + 2)
        offsets = tl.arange(0, block)
        best = tl.full((block,), 1024.0, tl.float64)
        idx = tl.full((block,), 2147483647, tl.int32)
        for start in tl.range(0, n, block):
            j = start + offsets
            a = tl.load(vertices + j, j < n, 0.0) - x
            b = tl.load(vertices + n + j, j < n, 0.0) - y
            c = tl.load(vertices + 2 * n + j, j < n, 0.0) - z
            d = a * a + b * b + c * c
            improve = (d < best) & (j < n)
            idx = tl.where(improve, j, idx)
            best = tl.where(improve, d, best)
        minimum = tl.min(best, axis=0)
        chosen = tl.min(tl.where(best == minimum, idx, 2147483647), axis=0)
        tl.store(result + row, tl.where(chosen < n, chosen, -1))
    else:
        tl.store(result + row, -1)


def _skew(v):
    x, y, z = v.unbind(-1)
    a = torch.zeros_like(x)
    return torch.stack((a, -z, y, z, a, -x, -y, x, a), -1).unflatten(-1, (3, 3))


def _increment(v, eye):
    # Rodrigues, analytic limit at zero, no host synchronization.
    theta = v.norm(dim=-1, keepdim=True).unsqueeze(-1) / torch.pi
    m = _skew(v)
    return (
        eye + torch.sinc(theta) * m + 0.5 * torch.sinc(theta * 0.5).square() * (m @ m)
    )


def _array(a):
    if torch.is_tensor(a):
        return a.detach().cpu().double().numpy()
    return np.asarray(a, dtype=np.float64)


class Surface:
    def __init__(self, vertices_mm, normals, device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for ICP")
        v, n = _array(vertices_mm), _array(normals)
        if (
            v.shape != n.shape
            or v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or not np.isfinite(n).all()
        ):
            raise ValueError("Expected finite V x 3 mesh vertices and vertex normals")
        # Vertices with identical XYZ may have different normals at a UV seam.
        # They share the same kd-tree leaf. Retain its order, even on GPU.
        order = cKDTree(v).indices
        self.vertices = torch.as_tensor(
            v[order], device=self.device, dtype=torch.float64
        )
        self.soa = self.vertices.T.contiguous()
        self.normals = torch.as_tensor(
            n[order], device=self.device, dtype=torch.float64
        )
        self.eye = torch.eye(3, device=self.device, dtype=torch.float64)
        self.damping = torch.eye(6, device=self.device, dtype=torch.float64) * 1e-5

    def _nearest(self, points, live):
        ids = torch.empty_like(
            live, dtype=torch.int32, memory_format=torch.contiguous_format
        )
        _closest[(ids.numel(),)](
            points.contiguous(),
            live.contiguous(),
            self.soa,
            ids,
            len(self.vertices),
            block=256,
            num_warps=4,
        )
        return ids

    def _fit(self, cloud, mask, R, t, active):
        best = R.new_full(active.shape, -1.0)
        best_R, best_t = R, t
        count = mask.sum(-1).clamp_min(1)
        for it in range(16):
            q = (cloud - t[..., None, :]) @ R
            ids = self._nearest(q, mask & active[..., None])
            ok = ids >= 0
            ix = ids.clamp_min(0)
            n = self.normals[ix]
            res = q - self.vertices[ix]
            dist2 = res.square().sum(-1)
            front = ((n @ R.mT) * cloud).sum(-1) < 0
            active = active & (ok.sum(-1) >= 24)
            support = ((front & ok) / (1.0 + dist2 / 25.0)).sum(-1) / count
            better = active & (support > best)
            best = torch.where(better, support, best)
            best_R = torch.where(better[..., None, None], R, best_R)
            best_t = torch.where(better[..., None], t, best_t)
            if it == 15:
                break
            scale = max(4.0, 15.0 - 1.5 * it)
            w = ok * (0.15 + 0.85 * front.double()) / (1.0 + dist2 / (scale * scale))
            a = torch.cat((torch.linalg.cross(q, n), n), -1)
            b = (res * n).sum(-1)
            H = a.mT @ (w[..., None] * a)
            g = ((b * w)[..., None, :] @ a).squeeze(-2)
            S = q.mT @ (w[..., None] * q)
            xyz = (w[..., None, :] @ q).squeeze(-2)
            H[..., :3, :3] += 0.08 * (
                S.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * self.eye - S
            )
            H[..., :3, 3:] += 0.08 * _skew(xyz)
            H[..., 3:, :3] = H[..., :3, 3:].mT
            H[..., 3:, 3:] += 0.08 * w.sum(-1)[..., None, None] * self.eye
            g += 0.08 * (
                w[..., None, :] @ torch.cat((torch.linalg.cross(q, res), res), -1)
            ).squeeze(-2)
            step, status = torch.linalg.solve_ex(
                H + self.damping, g[..., None], check_errors=False
            )
            step = step.squeeze(-1)
            rot, move = step.split(3, -1)
            factor = torch.maximum(
                rot.norm(dim=-1) / 0.15, move.norm(dim=-1) / 10
            ).clamp_min(1.0)
            rot = rot / factor[..., None]
            move = move / factor[..., None]
            active = (
                active
                & (status == 0)
                & ((rot.norm(dim=-1) >= 0.0004) | (move.norm(dim=-1) >= 0.04))
            )
            t = t + (R @ move[..., None]).squeeze(-1)
            R = R @ _increment(rot, self.eye)
        return best, best_R, best_t

    @torch.inference_mode()
    def refine(self, clouds_mm, R, t, scores, valid, selected):
        """Fit B requests for one CAD. Inputs may be NumPy arrays or tensors.

        clouds_mm contains B arrays [N_i,3] of at most 512 camera points each.
        R [B,H,3,3], t [B,H,3], scores and valid [B,H], selected [B].
        The caller omits requests without a valid selected pose.
        Returns CUDA tensors R,t,quality,support,slot in request order.
        """
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            return self._select(clouds_mm, R, t, scores, valid, selected)

    def _select(self, clouds_mm, R, t, scores, valid, selected):
        def tensor(a, dtype=torch.float64):
            return torch.as_tensor(a, dtype=dtype, device=self.device)

        R, t, scores = tensor(R), tensor(t), tensor(scores)
        live, sel = tensor(valid, torch.bool), tensor(selected, torch.long)
        B, H = scores.shape
        if not (
            B > 0
            and H > 0
            and R.shape == (B, H, 3, 3)
            and t.shape == (B, H, 3)
            and live.shape == (B, H)
            and sel.shape == (B,)
            and len(clouds_mm) == B
        ):
            raise ValueError(
                "Expected a nonempty batch of poses and matching point clouds"
            )
        rows = torch.arange(B, device=self.device)
        if not bool(((sel >= 0) & (sel < H) & live[rows, sel.clamp(0, H - 1)]).all()):
            raise ValueError("Expected a valid selection on every row")
        # Rank by original quality. The network winner always occupies slot 0.
        priority = scores.masked_fill(~live, -torch.inf).scatter(
            1, sel[:, None], torch.inf
        )
        ids = priority.argsort(dim=-1, descending=True, stable=True)[:, :4]
        keep = live[rows[:, None], ids]
        ids = torch.where(keep, ids, sel[:, None])
        r = R[rows[:, None], ids]
        tr = t[rows[:, None], ids] * 1000.0
        s = scores[rows[:, None], ids]
        points = [tensor(a) for a in clouds_mm]
        if any(x.ndim != 2 or x.shape[1] != 3 or len(x) > 512 for x in points):
            raise ValueError("Expected point clouds of shape [0..512,3] in mm")
        lengths = tensor([len(x) for x in points], torch.long)
        K = max(1, max(map(len, points)))
        cloud = torch.stack(
            [torch.nn.functional.pad(a, (0, 0, 0, K - len(a))) for a in points]
        )[:, None]
        mask = (
            torch.arange(K, device=self.device)[None, None, :] < lengths[:, None, None]
        )
        active = keep & (lengths[:, None] >= 60)
        support, fitted_R, fitted_t = self._fit(cloud, mask, r, tr, active)
        eligible = active & (support >= 0.32) & (fitted_t[..., 2] > 0)
        rank = (support * (0.5 + 0.5 * s)).masked_fill(~eligible, -torch.inf)
        choice = rank.argmax(-1)
        success = eligible.any(-1)
        slot = torch.where(success, ids[rows, choice], sel)
        return dict(
            R=torch.where(success[:, None, None], fitted_R[rows, choice], R[rows, sel]),
            t=torch.where(
                success[:, None], fitted_t[rows, choice] / 1000.0, t[rows, sel]
            ),
            quality=scores[rows, slot],
            support=torch.where(success, support[rows, choice], 0.0),
            slot=slot,
        )


def refine(
    vertices_mm, normals, clouds_mm, R, t, scores, valid, selected, device="cuda:0"
):
    """Convenience wrapper. Retain Surface for repeated requests of one CAD."""
    return Surface(vertices_mm, normals, device).refine(
        clouds_mm, R, t, scores, valid, selected
    )
