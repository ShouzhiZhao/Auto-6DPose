"""Independent 64-way correspondence grouping for V11-F.

Use the original P8 conditional distributions before peak truncation. The four
sampling strata each provide 4 reverse-probability and 12 broad proposals.
No annotated data enter this module. Optical Z without a sensor observation
is only a soft guide for partitioning, never a measurement in a rigid fit.
"""

import torch
import torch.nn.functional as F
from pose6d import v11f_pose as pose
from pose6d.v11f_bearing import perspective, bearing_error
from pose6d.geometry import _Procrustes

N = 64


@torch.no_grad()
def _grid(g, f):
    v = len(g["Q"])
    side = g["side"]
    h = side // 8
    fg = g["mask"] & (g["w"][:, None, None, None] > 1e-4)
    z = g["z"]
    measured = fg & (z > 0.02)
    median = (
        z.masked_fill(~measured, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()
    )
    measured = measured & ((z - median[:, None, None, None]).abs() < g["d"])
    # Select an actual foreground pixel inside each coarse cell. Prefer
    # measured Z, then proximity to its optical centre.
    p = torch.arange(side, device=z.device)
    r = ((p % 8) - 4).float().square()
    key = fg.float() * 4 + measured.float() * 4 - (r[None, :] + r[:, None]) / 64
    _, ptr = F.max_pool2d(key, 8, 8, return_indices=True)
    ptr = ptr.flatten(1)

    def read(x):
        return x.flatten(1).gather(1, ptr)

    uv = torch.stack((ptr % side, ptr // side), -1).float()
    ray, lift = pose._rays(g, uv[None])
    ray, lift = ray[0], lift[0]
    valid = read(fg)
    known = read(measured)
    prior = f["mono"]["depth"].float()
    guide = torch.where(known, read(z), read(prior)).clamp_min(0.02)
    world = g["b"][:, None] + lift * guide[..., None]
    local = world.view(v, h, h, 3)
    live = known.view(v, h, h)

    def tangent(axis):
        plus = local.roll(-1, axis) - local
        minus = local - local.roll(1, axis)
        good = live & live.roll(-1, axis) & (plus.norm(dim=-1) < 0.14 * g["d"])
        if axis == 1:
            good[:, -1, :] = False
        else:
            good[:, :, -1] = False
        return plus * good[..., None] + minus * good.roll(1, axis)[..., None]

    normal = F.normalize(torch.linalg.cross(tangent(1), tangent(2)), dim=-1, eps=1e-9)
    normal = normal.flatten(1, 2) * known[..., None]
    return dict(
        uv=uv.flatten(0, 1),
        ray=ray.flatten(0, 1),
        world=world.flatten(0, 1),
        normal=normal.flatten(0, 1),
        valid=valid.flatten(),
        known=known.flatten(),
        cam=torch.arange(v, device=z.device).repeat_interleave(h * h),
    )


def _groups(g, f, grid, spread):
    """V8-style compatibility and residual suppression, four disjoint sampling phases."""
    peaks = f["peaks"]
    logp = peaks["reverse_logp_p8"].float()
    if spread:
        logp = logp + 0.35 * peaks["logp_p8"].float()
    logp = logp.transpose(1, 2).flatten(0, 1)
    dev = logp.device
    count, modes = (216, 12) if spread else (144, 4)
    with torch.no_grad():
        # The first stratum uses the original V8 spacing. Others use
        # different offsets in both the observed grid and posterior CDF.
        phase = torch.arange(4, device=dev).float()
        tick = (
            torch.arange(count, device=dev)[None]
            + ((0.29 if spread else 0.50) + 0.25 * phase[:, None]) % 1
        ) / count
        ok = torch.where(grid["known"].sum() >= 6, grid["known"], grid["valid"])
        rank = ok.long().cumsum(0)
        # Sample ranks 1..M so a tick of zero cannot pick an invalid point.
        sel = torch.searchsorted(rank, (tick * rank[-1]).long() + 1).clamp_max(
            len(rank) - 1
        )
        logits = logp.detach()[sel]
        if spread:
            val, ids = logits.topk(96, -1)
            cdf = (val * (0.68 - 0.05 * phase[:, None, None])).softmax(-1).cumsum(-1)
            u = (sel.float() * 0.618033989 + phase[:, None] * 0.381966011).remainder(1)
            ticks = (u[..., None] + torch.arange(4, device=dev)) / 4
            ids = ids.gather(
                -1, torch.searchsorted(cdf, ticks.contiguous()).clamp_max(95)
            )
        else:
            # Keep the best four for the first stratum, then mix in
            # additional reverse hypotheses from ranks 5..10.
            order = logits.topk(10, -1).indices
            take = torch.tensor(
                [[0, 1, 2, 3], [0, 1, 4, 5], [0, 2, 5, 7], [0, 3, 6, 9]], device=dev
            )
            ids = order.gather(-1, take[:, None].expand(-1, count, -1))
        pix = sel.repeat_interleave(4, 1)
        anchors = ids.flatten(1)
        x = g["X"][:512][anchors] / g["d"]
        q = grid["world"][pix] / g["d"]
        dp = torch.cdist(x, x)
        dq = torch.cdist(q, q)
        known = grid["known"][pix]
        metric = known[:, :, None] & known[:, None, :]
        # Uncertain mono range only guides grouping. A calibrated camera
        # solver below fits those proposals using bearings exclusively.
        tol = torch.where(metric, 0.028, 0.115)
        adj = (
            (1 - torch.exp(-12 * dp))
            * (1 - torch.exp(-12 * dq))
            / (1 + ((dp - dq) / tol).square())
        )
        if spread:
            na = g["n"][:512][anchors]
            nb = grid["normal"][pix]
            good = nb.square().sum(-1) > 0.5
            angular = (na @ na.mT - nb @ nb.mT).square()
            adj *= torch.where(
                good[:, :, None] & good[:, None, :],
                0.12 + 0.88 / (1 + angular / 0.11),
                1.0,
            )
        valid = ok[pix]
    # Discrete support graph and seed decisions do not require gradients.
    # The posterior reliability used in each fit retains a path to P8.
    score = logp[pix, anchors]
    strength = ((score - score.detach().amax(1, keepdim=True)) * 0.4).exp() * valid
    with torch.no_grad():
        w = strength.detach().clone()
        rows = torch.arange(len(w), device=dev)

        def vote(z):
            return (adj @ z[..., None]).squeeze(-1)

        fields = []
        for _ in range(modes):
            center = (vote(w) * w).argmax(1)
            window = adj[rows, center]
            z = (window + 0.04) * w
            for _ in range(3):
                votes = vote(z)
                z = (
                    w
                    * window
                    * (votes / votes.amax(1, keepdim=True).clamp_min(1e-6)).square()
                )
            fields.append(z)
            w = w * (1 - window).square()
        fields = torch.stack(fields, 1)
        fields = fields / fields.sum(-1, keepdim=True).clamp_min(1e-10)
    weights = fields * (strength / strength.detach().clamp_min(1e-9))[:, None]
    return pix, anchors, weights


def _collect(g, grid, groups):
    """One representative per (query,view,CAD row); duplicates never add mass."""
    v = len(g["Q"])
    all_keys = []
    all_pixels = []
    all_weights = []
    for pix, ids, w in groups:
        k = w.shape[1]
        all_keys.append((grid["cam"][pix] * 512 + ids)[:, None].expand(-1, k, -1))
        all_pixels.append(pix[:, None].expand(-1, k, -1))
        all_weights.append(w)
    # Interleave the sampling strata so each 16-slot block has 4+12 fits.
    n = max(t.size(-1) for t in all_weights)

    def combine(xs):
        return torch.cat([F.pad(z, (0, n - z.size(2))) for z in xs], 1).flatten(0, 1)

    keys, pixels, weight = map(combine, (all_keys, all_pixels, all_weights))
    with torch.no_grad():
        dest = weight.new_zeros((N, v * 512))
        dest.scatter_reduce_(1, keys, weight.detach(), reduce="amax")
        row = torch.arange(n, device=keys.device).expand_as(keys)
        win = row.masked_fill(weight.detach() < dest.gather(1, keys), n)
        pick = keys.new_full(dest.shape, n)
        pick.scatter_reduce_(1, keys, win, reduce="amin")
        chosen = pick.clamp_max(n - 1)
        place = pixels.gather(1, chosen).view(N, v, 512)
        valid = (pick < n) & (dest > 0)
    w = weight.gather(1, chosen) * valid
    w = w.view(N, v, 512) * g["w"][None, :, None]
    return dict(
        weight=w,
        ray=grid["ray"][place],
        world=grid["world"][place],
        uv=grid["uv"][place],
        measured=grid["known"][place] & valid.view(N, v, 512),
    )


def _align(g, X, obs):
    d = g["d"]
    w = obs["weight"] * obs["measured"]
    mass = w.sum(1)
    z = mass.sum(1, keepdim=True).clamp_min(1e-8)
    weights = mass / z
    p = X.float() / d
    q = (obs["world"] * w[..., None]).sum(1) / mass[..., None].clamp_min(1e-8) / d
    cx = weights @ p
    cy = (q * weights[..., None]).sum(1)
    H = (weights[..., None] * (p[None] - cx[:, None])).mT @ (q - cy[:, None])
    with torch.no_grad():
        sv = torch.linalg.svdvals(H)
        ok = (sv[:, 1] > 1e-5) & (
            (weights > weights.amax(1, keepdim=True) * 0.01).sum(1) >= 6
        )
    safe = torch.where(ok[:, None, None], H, torch.eye(3, device=H.device))
    R = _Procrustes.apply(safe)
    u = d * (cy - pose._mat(R, cx))
    ok = ok & pose._rotation_valid(R) & (u.detach()[:, 2] > 0.01)
    return R, u, ok


def proposals(g, f):
    """64 geometry candidates in reference camera coordinates, centred at the CAD mean."""
    X = g["X"][:512]
    grid = _grid(g, f)
    obs = _collect(g, grid, [_groups(g, f, grid, j) for j in (False, True)])
    Rm, um, metric = _align(g, X, obs)
    # DLT handles planar parts, the tangent fit handles calibrated perspective.
    # Both are detached initializers. Fixed correspondences and a differentiable
    # final bearing update train the ray path, without injecting predicted Z.
    with torch.no_grad():
        Rd, ud, good = pose._dlt(g, X, obs)
        Rp, up, stable = perspective(g, X, obs)
        use = stable & (
            ~good
            | (bearing_error(g, X, Rp, up, obs) < bearing_error(g, X, Rd, ud, obs))
        )
        R = torch.where(use[:, None, None], Rp, Rd)
        u = torch.where(use[:, None], up, ud)
        bearing = (
            (good | stable) & (u[:, 2] > 0.01) & (u[:, 2] < 100) & u.isfinite().all(-1)
        )
        R = torch.where(bearing[:, None, None], R, torch.eye(3, device=R.device))
        u = torch.where(bearing[:, None], u, u.new_tensor([0.0, 0.0, 1.0]))
        for radius in (0.18, 0.095):
            R, u, _ = pose._step(g, X, R, u, obs, radius)
    Rr, ur, _ = pose._step(g, X, R, u, obs, 0.055)
    R = torch.where(metric[:, None, None], Rm, Rr)
    u = torch.where(metric[:, None], um, ur)
    valid, count = pose._safe_pose(g, X, R, u, obs)
    valid = valid & (metric | bearing)
    return R, u, valid, torch.where(metric, 3, 4), count
