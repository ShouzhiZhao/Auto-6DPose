"""Metric residual refinement for one calibrated rig. Translations are in metres.

No GT input to the solver. Rasterization and sample assignment are discrete.
Local weights, residual correction, the normal equation and the pose update
are trained jointly. The original pose is always available on rejection.
"""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pose6d import v11f_pose as geo
from . import v11t_context as context
from pose6d.v11f_render import render_poses

K_TOP = 4
WIDTHS = (9, 7, 5, 5, 3, 3)


def blur(a, k):
    return F.avg_pool2d(a, k, 1, k // 2)


def dilate(a, k):
    return F.max_pool2d(a, k, 1, k // 2)


def edges(a):
    return dilate(a, 3) + dilate(-a, 3)


def gradient(a):
    return torch.stack([(a.roll(-1, j) - a.roll(1, j)) * 0.5 for j in (-1, -2)], -1)


def ratio(a, b):
    return a.sum((-2, -1)) / b.sum((-2, -1)).clamp_min(1.0)


@torch.no_grad()
def observe(x, side):
    def resize(key, mode):
        return F.interpolate(x[key][0].float(), size=side, mode=mode)[:, 0][None]

    valid = resize("pixel_valid", "area") > 0.99
    m = resize("mask", "area").clamp(0, 1) * valid
    depth = resize("depth", "nearest-exact") if "depth" in x else torch.zeros_like(m)
    seen = valid & depth.isfinite() & (depth > 0.02)
    depth = depth.masked_fill(~seen, 0.0)
    inside = (dilate(1.0 - m, 3) < 0.05) & seen
    rgb = x["rgb"][0].float().mean(1, keepdim=True)
    luma = F.interpolate(rgb, size=side, mode="area")[:, 0][None]
    K = x["K"][0].float().clone()
    scale = side / x["rgb"].shape[-1]
    K[:, :2] *= scale
    K[:, :2, 2] += 0.5 * (scale - 1)
    v, h = torch.meshgrid(
        *[torch.arange(side, device=K.device).float()] * 2, indexing="ij"
    )
    uv = torch.stack((h, v, torch.ones_like(v)), dim=-1)
    ray = (uv.reshape(-1, 3) @ torch.linalg.inv(K).mT).reshape(len(K), side, side, 3)
    rig = x["view_to_ref"][0].float()
    return dict(
        K=K,
        Q=rig[:, :3, :3],
        b=rig[:, :3, 3],
        d=x["diameter"].float().reshape(()).clamp_min(1e-5),
        m=m,
        valid=valid,
        depth=depth,
        seen=seen,
        inside=inside,
        edge=edges((m > 0.5).float()),
        ray=ray,
        side=side,
        rgb=gradient(luma),
        uv=uv[..., :2].reshape(-1, 2),
    )


@torch.no_grad()
def score(a, z):
    valid = a["valid"]
    sil = (z > 0).float()
    m = a["m"]
    edge = edges(sil)
    close = lambda x: dilate(x, 3)
    ref = a["edge"]
    score = (
        0.4 * ratio(m * sil, m)
        + 0.2 * ratio(m * sil, sil * valid)
        + 0.25 * ratio(edge * close(ref) * valid, edge * valid)
        + 0.15 * ratio(ref * close(edge) * valid, ref * valid)
    )
    use = a["inside"]
    scale = (0.0015 + 0.001 * a["depth"].square() + 0.006 * a["d"]).clamp(0.002, 0.012)
    metric = ratio(use * sil / (1 + ((z - a["depth"]) / scale).square()), use.float())
    avail = (use.float().sum((-2, -1)) / 128.0).clamp(max=1.0)
    return score, metric, avail


def gather(a, ids):
    return a.expand(*ids.shape[:2], -1, -1).flatten(2).gather(-1, ids)


def vector(a, ids):
    return (
        a.expand(*ids.shape[:2], -1, -1, -1)
        .flatten(2, 3)
        .gather(2, ids[..., None].expand(-1, -1, -1, a.shape[-1]))
    )


@torch.no_grad()
def measurements(a, z, u, width, base_quality):
    # Pick silhouette samples by strength and depth samples by a uniform
    # stratified traversal of valid projected surfaces in each view.
    h, v, s, _ = z.shape
    d = a["d"]
    silhouette = (z > 0).float()
    sm = blur(silhouette, width)
    fg = blur(a["m"], width)
    grad = gradient(sm)
    strength = grad.square().sum(-1) * a["valid"]
    strength[:, :, :2] = 0
    strength[:, :, -2:] = 0
    strength[:, :, :, :2] = 0
    strength[:, :, :, -2:] = 0
    top, ei = strength.flatten(2).topk(768, dim=2)
    zz = gather(dilate(z, width), ei)
    eg = vector(grad, ei)
    err = gather(sm - fg, ei)
    ok = (top > 1e-6) & (zz > 0.01)
    # Robust plane normals from the current CAD z buffer. Depth jumps and
    # unsupported mask boundaries may not create 3D correspondences.
    zv = a["depth"]
    valid = (
        a["inside"]
        & (z > 0.01)
        & ((z - zv).abs() < (d * 0.08 + 0.003))
        & (dilate(z, 3) + dilate(-z, 3) < (0.04 * d + 0.002))
        & (dilate(zv, 3) + dilate(-zv, 3) < 0.012)
    )
    valid[:, :, :2] = False
    valid[:, :, -2:] = False
    valid[:, :, :, :2] = False
    valid[:, :, :, -2:] = False
    n = 512
    count = valid.flatten(2).int().cumsum(-1, dtype=torch.int32)
    pos = ((torch.arange(n, device=z.device) + 0.5) * count[:, :, -1:] / n).long()
    di = torch.searchsorted(count, pos.int() + 1).clamp_max(s * s - 1)
    use = (count[:, :, -1:] > 16) & (pos != pos.roll(1, -1))
    ids = torch.cat((ei, di), -1)
    ray = vector(a["ray"][None], ids)

    def lift(offset):
        ix = di + offset
        ix = ix.clamp(0, s * s - 1)
        return vector(a["ray"][None], ix) * gather(z, ix)[..., None]

    normal = F.normalize(
        torch.linalg.cross(lift(1) - lift(-1), lift(s) - lift(-s)), dim=-1, eps=1e-12
    )
    nz = (normal * ray[:, :, 768:]).sum(-1)
    use = use & (nz.abs() > 0.12)
    observed = gather(zv, di)
    predicted = gather(z, di)
    # Image Jacobian, residual and plane Jacobian share the same six
    # object-centric coordinates. Both terms are normalized by CAD diameter.
    cam = eg @ a["K"][:, :2]
    cam[..., 2] -= (cam * ray[:, :, :768]).sum(-1)
    cam = cam * (d / zz.clamp_min(0.02))[..., None]
    metric = (observed - predicted) * nz / d
    origin = a["b"][None, :, None]
    zall = torch.cat((zz, predicted), -1)
    point = (ray * zall[..., None]) @ a["Q"].mT + origin
    local = (point - u[:, None, None]) / d
    normals = torch.cat((cam, normal), dim=2) @ a["Q"].mT
    J = torch.cat((torch.linalg.cross(local, normals), normals), -1)
    b = torch.cat((err, metric), -1)
    occ = (
        gather(a["seen"], ei)
        & (zz > gather(zv, ei) + 0.03 * d + 0.003)
        & (gather(a["m"], ei) < 0.5)
    )
    edge_weight = ok.float() / (1 + (err / 0.42).square())
    edge_weight = edge_weight * torch.where(occ, 0.15, 1.0)
    plane_weight = use.float() / (1 + (metric / (0.012 + width * 0.001)).square())
    basic = torch.cat((edge_weight, plane_weight), dim=2)
    depth = gather(zv, ids)
    has = gather(a["seen"], ids)
    is_plane = torch.zeros_like(b)
    is_plane[:, :, 768:] = 1.0
    gap = ((zall - depth) / d) * has
    direction = torch.cat((F.normalize(eg, dim=-1), normal[..., :2]), 2)
    values = torch.stack(
        (
            is_plane,
            gather(a["m"], ids),
            gather(silhouette, ids),
            gather(fg, ids),
            gather(sm, ids),
            basic,
            has.float(),
            (gap * 40).tanh(),
            ((zall - depth) * has * 500).tanh(),
            (b * (1 + is_plane * 40)).tanh(),
            base_quality[..., None].expand_as(b),
            torch.full_like(b, width / 9),
        ),
        dim=-1,
    )
    attr = torch.cat(
        (
            values,
            direction,
            vector(a["rgb"], ids) * 4,
            local.clamp(-1, 1),
            ray[..., :2],
            (normals * 0.1).tanh(),
        ),
        dim=-1,
    )
    return J, b, basic, attr, a["uv"][ids], top.sqrt()


def scaled_gradient(x, scale):
    return x.detach() + scale * (x - x.detach())


class PrecisionRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank_context = context.CandidateContext()
        self.refine_context = context.MetricContext()
        self.feature = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32))
        self.local = nn.Sequential(
            nn.Linear(56, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU()
        )
        self.weight = nn.Linear(64, 2)
        self.camera = nn.Sequential(nn.Linear(64 + 5, 64), nn.GELU(), nn.Linear(64, 3))
        self.guard = nn.Sequential(nn.Linear(64 + 10, 64), nn.GELU(), nn.Linear(64, 1))
        for layer in [self.weight, self.camera[-1], self.guard[-1]]:
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)

    def forward(self, x, o, p2=None, latent=None):
        with torch.autocast(x["rgb"].device.type, enabled=False):
            return self.solve(x, o, p2, latent)

    def solve(self, x, o, p2, latent):
        live = o["valid"]
        # Keep the native first choice. Invalid padding slots never produce poses.
        first = o["selected"].long()
        score0 = o["ranking_logit"].float().masked_fill(~live, -1e6)
        ids = score0.scatter(0, first[None], score0.new_tensor([1e6])).argsort(
            descending=True, stable=True
        )[:K_TOP]
        ok = live[ids]
        hypothesis = (
            latent[ids].float()
            if latent is not None
            else x["points"].new_zeros(len(ids), context.WIDTH)
        )
        R0 = o["R"][ids].float()
        t0 = o["t"][ids].float()
        center = x["points"][0].float().mean(0)
        R0 = torch.where(ok[:, None, None], R0, torch.eye(3, device=R0.device))
        t0 = torch.where(ok[:, None], t0, t0.new_tensor([0.0, 0.0, 1.0]))
        R = scaled_gradient(R0, 0.15)
        u = scaled_gradient(t0 + R0 @ center, 0.15)
        side = min(x["rgb"].shape[-1], 384)
        a = observe(x, side)
        d = a["d"]
        z = render_poses(x, R, u - R @ center, side)
        shape0, z0, seen = score(a, z)
        trust = o.get("camera_trust")
        gate = (
            torch.ones_like(shape0)
            if trust is None
            else scaled_gradient(trust[ids].float(), 0.2)
        )
        depth_multi = shape0.shape[1] > 1
        # Suppress repeated measurements of the same depth sensor in a rig.
        # Camera priors have a floor so an initially incorrect gate can recover.
        good = shape0.clamp(0.05, 1.0)
        views = (0.05 + 0.95 * gate) * good.square()
        combined = lambda a: (views.detach() * a).sum(1) / views.detach().sum(
            1
        ).clamp_min(0.01)
        confident = ((combined(shape0) - 0.59) / 0.21).clamp(0, 1)
        identity = torch.eye(6, device=z.device)
        for width in WIDTHS:
            J, b, w, attr, uv, mag = measurements(a, z, u, width, shape0)
            if p2 is None:
                image = J.new_zeros((*b.shape, 96))
            else:
                image = geo._sample(p2, uv, side)
            token = self.local(torch.cat((attr, self.feature(image)), dim=-1))
            metadata = torch.stack(
                [
                    shape0,
                    z0,
                    seen.expand_as(z0),
                    gate,
                    torch.full_like(gate, width / 9),
                ],
                -1,
            )
            token = self.refine_context(token, w, uv, side, hypothesis, metadata)
            weights, offset = self.weight(token).unbind(-1)
            pooled = (token * w[..., None]).sum(2) / w.sum(-1, keepdim=True).clamp_min(
                1.0
            )
            feat = torch.cat(
                (
                    pooled,
                    torch.stack(
                        [
                            shape0,
                            z0,
                            seen.expand_as(z0),
                            gate,
                            torch.full_like(gate, width / 9),
                        ],
                        dim=-1,
                    ),
                ),
                dim=-1,
            )
            edge_strength, dep_strength, damping = self.camera(feat).unbind(-1)
            # Learn a bounded correction in pixels at boundaries, and metres for Z.
            correction = offset.tanh()
            eb = b[:, :, :768] + 0.45 * correction[:, :, :768] * mag
            db = b[:, :, 768:] + 0.0008 * correction[:, :, 768:] / d
            local = w * (2 * weights.sigmoid()) * views[..., None]
            ew = local[:, :, :768] * (2 * edge_strength.sigmoid())[..., None]
            dw = local[:, :, 768:] * (2 * dep_strength.sigmoid())[..., None]

            def system(j, y, weight):
                jt = j.mT * weight[:, :, None]
                return (jt @ j).sum(1), (jt @ y[..., None]).sum(1)

            He, Be = system(J[:, :, :768], eb, ew)
            Hd, Bd = system(J[:, :, 768:], db, dw)
            scale = He.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1.0)
            m = (0.012 if depth_multi else 0.9) * (1 - 0.90 * confident)
            f = m * scale / Hd.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(2.0)
            H = He + f[:, None, None] * Hd
            B = Be + f[:, None, None] * Bd
            lam = 0.01 + scale * (0.0015 if depth_multi else 0.004) * torch.exp(
                damping.mean(-1).tanh()
            )
            step = torch.linalg.solve(H + lam[:, None, None] * identity, B).squeeze(-1)
            step = step * (0.045 / step.norm(dim=-1, keepdim=True).clamp_min(0.045))
            R = geo._exp(step[:, :3]) @ R
            u = u + step[:, 3:] * d
            t = u - R @ center
            z = render_poses(x, R, t, side)
        shape1, z1, _ = score(a, z)
        shift = (u - (t0 + R0 @ center)).norm(dim=-1)
        rotation = (R - R0).flatten(1).norm(dim=-1)
        summary = torch.stack(
            [
                combined(shape0),
                combined(shape1),
                combined(z0),
                combined(z1),
                (combined(shape1 - shape0) * 10).tanh(),
                (combined(z1 - z0) * 10).tanh(),
                (shift / d * 20).tanh(),
                (shift * 300).tanh(),
                rotation,
                combined(seen.expand_as(gate)),
            ],
            dim=-1,
        )
        guard = self.guard(torch.cat((pooled.mean(1), summary), dim=-1)).flatten()
        with torch.no_grad():
            before, after, prior, final = summary[:, :4].unbind(-1)
            # A disagreement between masks is not evidence for a pose change.
            agreeing = ((shape1 > 0.82) & (shape1 >= shape0 - 0.005)).sum(1)
            clean = (
                (after > 0.865)
                & (after > before + 0.001)
                & (final >= prior - 0.045)
                & (agreeing >= (2 if depth_multi else 1))
            )
            verified = (
                (final > prior + 0.035)
                & (final > 0.35)
                & (after > before - 0.012)
                & ((z1 > z0 + 0.005).sum(1) >= (2 if depth_multi else 1))
            )
            safe = (
                (shift < d * 0.045)
                & (rotation < 0.20)
                & (t[:, 2] > 0.015)
                & geo._rotation_valid(R)
            )
            # A single mask cannot constrain axial scale reliably.
            supported = (
                clean
                if depth_multi
                else clean
                & (
                    (final > prior + 0.002)
                    | ((seen[:, 0] == 0) & (after > 0.945) & (shift < 0.009 * d))
                )
            )
            accept = ok & safe & (supported | verified) & (guard > -1.0)
        return dict(
            ids=ids,
            accept=accept,
            R=torch.where(accept[:, None, None], R, R0),
            t=torch.where(accept[:, None], t, t0),
            trial_R=R,
            trial_t=t,
            base_R=R0,
            base_t=t0,
            valid=ok,
            logit=guard,
            shape=shape1,
            feature=summary,
        )


def surface_errors(x, y, R, t):
    """Separate object-frame symmetry minima. Compute sub-mm errors in fp32.

    Select the representative without a gradient. Re-evaluate its entire
    surface with gradients to the pose and its metric residual factors.
    """
    points = x["points"][0].float()
    rg, tg, _ = geo._orbit(y, points.new_zeros(3))
    pred = points @ R.mT + t[:, None]
    with torch.no_grad():
        best = t.new_full((len(t),), torch.inf)
        index = torch.zeros_like(best, dtype=torch.long)
        for first in range(0, len(rg), 32):
            truth = points @ rg[first : first + 32].mT + tg[first : first + 32, None]
            err = torch.linalg.vector_norm(pred[:, None] - truth[None], dim=-1).amax(-1)
            value, ids = err.min(1)
            index = torch.where(value < best, first + ids, index)
            best = torch.minimum(best, value)
    target = points @ rg[index].mT + tg[index, None]
    err = torch.linalg.vector_norm(pred - target, dim=-1) * 1000
    shift = (t - tg[index]).norm(dim=-1) * 1000
    raw = (t - y["t"].reshape(-1, 3)[0].float()).norm(dim=-1) * 1000
    return dict(maximum=err.amax(1), mean=err.mean(1), shift=shift, origin=raw)


def penalty(e):
    # Mean surface error and aligned origin supply dense gradients even
    # when the hardest sampled vertex changes from one iteration to another.
    return (
        0.4 * torch.log1p(e["mean"] / 0.5)
        + 0.35 * torch.log1p(e["maximum"])
        + 0.25 * torch.log1p(e["shift"] / 0.5)
    )


def objective(x, y, q):
    d = x["diameter"].reshape(()) * 1000.0
    n = len(q["ids"])
    all_errors = surface_errors(
        x,
        y,
        torch.cat((q["base_R"].detach(), q["trial_R"])),
        torch.cat((q["base_t"].detach(), q["trial_t"])),
    )
    old = {k: v[:n] for k, v in all_errors.items()}
    new = {k: v[n:] for k, v in all_errors.items()}
    active = q["valid"] & y["positive"].bool().reshape(())
    within = active & (old["maximum"] < d * 0.15)
    first = torch.arange(n, device=d.device) == 0
    weight = within.float() * (1 + first.float())
    start = penalty(old).detach()
    cost = penalty(new)
    # Detached trial labels calibrate the acceptance gate even on rejected
    # updates. Neither the branch nor the weight can suppress supervision.
    delta = (start - cost).detach()
    gate_target = torch.sigmoid(7.0 * delta)
    bce = F.binary_cross_entropy_with_logits(q["logit"], gate_target, reduction="none")

    def avg(z):
        return (z * weight).sum() / weight.sum().clamp_min(1.0)

    precise = avg(cost)
    guard = avg(bce)
    regret = avg(F.relu(cost - start - 0.01))
    loss = 0.105 * precise + 0.09 * regret + 0.08 * guard
    with torch.no_grad():
        accept = q["accept"] & active
        m0 = old["maximum"][0]
        m = torch.where(accept[0], new["maximum"][0], m0)
        t0 = old["origin"][0]
        t = torch.where(accept[0], new["origin"][0], t0)
        stats = dict(
            polish_loss=loss,
            polish_fit=precise,
            polish_regret=regret,
            polish_gate=guard,
            polish_accepted=accept[0],
            polish_raw_mm=m0 * active[0],
            polish_final_mm=m * active[0],
            polish_trans_mm=t * active[0],
            polish_raw_trans_mm=t0 * active[0],
            polish_before1=(m0 < 1) & active[0],
            polish_after1=(m < 1) & active[0],
            polish_after05=(m < 0.5) & active[0],
            polish_before05=(m0 < 0.5) & active[0],
            polish_before_t1=(t0 < 1) & active[0],
            polish_after_t1=(t < 1) & active[0],
            polish_after_t05=(t < 0.5) & active[0],
            polish_before_t05=(t0 < 0.5) & active[0],
            polish_within=within[0],
            polish_gain1=accept[0] & (m < 1) & (m0 >= 1),
            polish_loss1=accept[0] & (m >= 1) & (m0 < 1),
            polish_gain5=accept[0] & (m < 5) & (m0 >= 5),
            polish_loss5=accept[0] & (m >= 5) & (m0 < 5),
            polish_before5=active[0] & (m0 < 5),
            polish_after5=active[0] & (m < 5),
            polish_valid=active[0],
        )
    return loss, {k: v.detach().float().reshape(()) for k, v in stats.items()}
