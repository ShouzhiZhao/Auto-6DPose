"""Single-instance pose. All internal translations are metric CAD centroids.

A leading hypothesis axis is never a camera or batch axis. Only the fitting
and verification rows of a *single* physical object are processed here.
"""

import math
import torch
from torch.nn import functional as F


def _run(fn, *args):
    return fn(*args)


def _mat(y, x):
    return (y @ x.unsqueeze(-1)).squeeze(-1)


def _hat(x):
    i, j, k = x.unbind(-1)
    z = torch.zeros_like(i)
    return torch.stack((z, -k, j, k, z, -i, -j, i, z), -1).unflatten(-1, (3, 3))


def _exp(x):
    a = _hat(x)
    theta = x.norm(dim=-1)[..., None, None] / math.pi
    return (
        torch.eye(3, device=x.device)
        + torch.sinc(theta) * a
        + 0.5 * torch.sinc(0.5 * theta).square() * (a @ a)
    )


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-5)


def _limit(x, cap):
    return x * torch.rsqrt(1 + (x / cap).square().sum(-1, keepdim=True))


def _proper6(x):
    a, b = x.chunk(2, -1)
    u = _unit(a)
    v = _unit(b - (u * b).sum(-1, keepdim=True) * u)
    return torch.stack((u, v, torch.linalg.cross(u, v)), -1)


def _rotation_valid(R):
    # Geometric tolerances are below the BF16 spacing near 1.
    with torch.autocast(R.device.type, enabled=False):
        R = R.float()
        return (
            R.isfinite().all((-2, -1))
            & ((R.mT @ R - torch.eye(3, device=R.device)).abs().amax((-2, -1)) < 2e-4)
            & (torch.linalg.det(R) > 0.999)
        )


def _rig(x, features):
    p = x["points"][0].float()
    center = p.mean(0)
    d = x["diameter"].float().reshape(()).clamp_min(1e-6)
    mask = x["mask"][0].float()
    v = len(mask)
    device = p.device
    T = x["view_to_ref"][0].float()
    good = (
        x["view_valid"].reshape(v).bool()
        if "view_valid" in x
        else torch.ones(v, device=device, dtype=torch.bool)
    )
    usable = (
        x["pixel_valid"][0].bool()
        if "pixel_valid" in x
        else torch.ones_like(mask, dtype=torch.bool)
    )
    fg = (mask > 0.5) & usable & good[:, None, None, None]
    depth = x["depth"][0].float() if "depth" in x else torch.zeros_like(mask)
    depth = torch.where(usable & depth.isfinite() & (depth > 0.02), depth, 0.0)
    K = x["K"][0].float()
    weight = features["camera_weight"].float().reshape(v).clamp(0, 1) * fg.flatten(1).any(1)
    sym = x.get("symmetries", torch.eye(4, device=device)[None]).float().reshape(-1, 4, 4)
    if "sym_valid" in x:
        sym = sym[x["sym_valid"].reshape(-1).bool()]
    axis = x.get("symmetry_axis")
    if axis is not None:
        axis = _unit(axis.float().reshape(3))
    return dict(
        Q=T[:, :3, :3],
        b=T[:, :3, 3],
        K=K,
        invK=torch.linalg.inv(K),
        center=center,
        d=d,
        points=p,
        X=p - center,
        n=_unit(x["normals"][0].float()),
        mask=fg,
        usable=usable,
        z=depth,
        w=weight,
        sym=sym,
        axis=axis,
        side=mask.shape[-1],
    )


def _project(g, X, R, u):
    ref = X @ R.mT + u[:, None]
    xyz = (ref[:, None] - g["b"][None, :, None]) @ g["Q"][None]
    px = xyz @ g["K"][None].mT
    return px[..., :2] / px[..., 2:].clamp_min(0.005), xyz


def _rays(g, uv):
    optical = (F.pad(uv, (0, 1), value=1.0) @ g["invK"][None].mT) @ g["Q"][None].mT
    return _unit(optical), optical


def _origin(g, R, u):
    return u - R @ g["center"]


def _sample(image, uv, side, mode="bilinear"):
    # image [V,C,H,W], uv [hypotheses,V,A,...,2], no materialized map copies.
    grid = ((uv + 0.5) * (2.0 / side) - 1.0).transpose(0, 1)
    values = F.grid_sample(
        image.float(), grid.reshape(len(image), -1, 1, 2), mode=mode, align_corners=False
    )
    return values.squeeze(3).mT.reshape(*grid.shape[:-1], -1).transpose(0, 1)


def _prior(g, features):
    mask = g["mask"][:, 0]
    v, h, w = mask.shape
    xx = torch.arange(w, device=mask.device).float()
    yy = torch.arange(h, device=mask.device).float()
    mass = mask.sum((1, 2)).clamp_min(1)
    x = (mask.sum(1) * xx).sum(1) / mass
    y = (mask.sum(2) * yy).sum(1) / mass
    span = torch.maximum(mask.any(1).sum(1), mask.any(2).sum(1)).clamp_min(1)
    optical = _mat(g["Q"] @ g["invK"], torch.stack((x, y, torch.ones_like(x)), 1))
    z = g["z"][:, 0]
    measured = (z > 0.02) & mask
    known = measured.sum((1, 2)) >= 6
    raw = z.masked_fill(~measured, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()
    size = g["K"][:, 0, 0] * g["d"] / span
    mono = features.get("mono", {})
    prior = mono["prior_m"].float().reshape(v) if "prior_m" in mono else size
    if "depth" in mono and "confidence" in mono:
        cert = mono["confidence"][:, 0].float() * mask
        total = cert.sum((1, 2))
        mean = (mono["depth"][:, 0].float() * cert).sum((1, 2)) / total.clamp_min(1e-5)
        prior = torch.where(total > 1e-3, mean, prior)
    center = torch.where(known, raw, prior.clamp_min(0.02))
    weight = g["w"] * torch.where(known.any(), known.float(), 1.0)
    pos = g["b"] + optical * center[:, None]
    return (pos * weight[:, None]).sum(0) / weight.sum().clamp_min(1e-6), known.any()


def _gather(values, idx):
    # values [V,A,K,...], idx [H,V,A].
    v, a = values.shape[:2]
    vi = torch.arange(v, device=values.device)[None, :, None]
    ai = torch.arange(a, device=values.device)[None, None]
    return values[vi, ai, idx]


@torch.no_grad()
def _distinct(uv, weight, side):
    """One winner in each 4px cell and one per CAD anchor per camera."""
    x, y = uv.floor().long().unbind(-1)
    code = (y.clamp(0, side - 1) // 4) * ((side + 3) // 4) + (x.clamp(0, side - 1) // 4)
    limit = ((side + 3) // 4) ** 2
    best = weight.new_full((*code.shape[:2], limit), -torch.inf)
    best.scatter_reduce_(-1, code, weight, "amax")
    rows = torch.arange(code.size(-1), device=uv.device).expand_as(code)
    winner = rows.masked_fill(weight < best.gather(-1, code), code.size(-1))
    ids = code.new_full(best.shape, code.size(-1))
    ids.scatter_reduce_(-1, code, winner, "amin")
    return (ids.gather(-1, code) == rows) & (weight > 0)


def _select(g, f, logp, R, u, sigma):
    uv = f["uv"].float()
    v, a, k = uv.shape[:3]
    X = g["X"][:a]
    proj, xyz = _project(g, X, R, u)
    # A widening variance during initialization lets an imperfect prior find its basin.
    diff = uv[None] - proj[..., None, :]
    c = f["cov"].float()
    xx, yy, xy = c[..., 0, 0] + sigma**2, c[..., 1, 1] + sigma**2, c[..., 0, 1]
    du, dv = diff.unbind(-1)
    e2 = (
        (yy * du.square() + xx * dv.square() - 2 * xy * du * dv)
        / (xx * yy - xy.square()).clamp_min(0.003)
    ).clamp_min(0.0)
    dz = (xyz[..., 2, None] - f["depth"].float()) / g["d"]
    cost = 1.5 * torch.log1p(e2 / 4.0) + 0.6 * torch.log1p((dz / 0.08).square()) * f["measured"]
    joint = (logp[..., :k] - cost).masked_fill(~f["valid"][None], -1e4)
    marginal = torch.cat([joint, logp[..., k:]], -1).logsumexp(-1)
    idx = joint.argmax(-1)
    loc = _gather(uv, idx)
    best = joint.gather(-1, idx[..., None]).squeeze(-1)
    weight = (best - marginal).exp().clamp_max(1.0) * g["w"][None, :, None]
    valid = _gather(f["valid"], idx) & (g["w"][None, :, None] > 1e-4)
    # Rotate the spatial/normal preference over queries; all visible regions remain eligible.
    j = torch.arange(len(R), device=uv.device) % 8
    preferred = torch.stack((torch.cos(j * math.pi / 4), torch.sin(j * math.pi / 4)), 1)
    sector = ((loc / g["side"] - 0.5) * preferred[:, None, None]).sum(-1)
    nz = g["n"][:a] @ torch.cat([preferred, (j % 2 * 2 - 1).float()[:, None]], 1).T
    bias = (sector + 0.6 * nz.T[:, None]).clamp(-1.5, 1.5).exp()
    weight = weight * valid * bias
    weight = weight * _distinct(loc, weight, g["side"])
    return dict(
        uv=loc,
        ray=_gather(f["rays"].float(), idx),
        measured=_gather(f["measured"], idx) & valid,
        world=_gather(f["observed"].float(), idx),
        cov=_gather(c, idx),
        weight=weight,
        nll=-marginal,
        valid=valid,
        idx=idx,
    )


def _translation(g, X, R, obs):
    ray = obs["ray"]
    w = obs["weight"]
    w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-8)
    P = torch.eye(3, device=X.device) - ray[..., None] * ray[..., None, :]
    A = w[..., None, None] * P
    y = g["b"][None, :, None] - (X @ R.mT)[:, None]
    return torch.linalg.solve(
        A.sum((1, 2)) + 1e-7 * torch.eye(3, device=X.device), _mat(A, y).sum((1, 2))[..., None]
    ).squeeze(-1)


@torch.no_grad()
def _dlt(g, X, obs):
    """Per-query calibrated DLT from the strongest view, including planar homography."""
    weight = obs["weight"]
    row = torch.arange(len(weight), device=weight.device)
    view = weight.sum(-1).argmax(-1)
    w = weight[row, view]
    w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
    ray = obs["ray"][row, view].double()
    eye = torch.eye(3, device=ray.device, dtype=torch.float64)
    P = eye - ray[..., None] * ray[..., None, :]
    p = (X / g["d"]).double()
    center = w.double() @ p
    q = p[None] - center[:, None]
    e, U = torch.linalg.eigh(q.mT @ (q * w.double()[..., None]))
    planar = e[:, 0] < (e[:, 2] * 1e-4)

    def fit(pts):
        pts = F.pad(pts, (0, 1), value=1.0)
        size = pts.size(-1)
        h = torch.einsum("bni,bnj,bnrs,bn->brisj", pts, pts, P, w.double()).reshape(
            len(w), 3 * size, 3 * size
        )
        _, vec = torch.linalg.eigh(h)
        return vec[..., 0].reshape(len(w), 3, size)

    raw = fit(q)[:, :, :3]
    sign = torch.where(torch.linalg.det(raw) < 0, -1.0, 1.0)
    u, _, vh = torch.linalg.svd(raw * sign[:, None, None])
    correction = eye.expand_as(u).clone()
    correction[:, 2, 2] = torch.linalg.det(u @ vh).sign()
    dense = u @ correction @ vh
    x, y = U[:, :, 2], U[:, :, 1]
    basis = torch.stack([x, y, torch.linalg.cross(x, y)], -1)
    hom = fit((q @ basis)[..., :2])
    # Disambiguate projective sign using the observed forward direction.
    sign = torch.where((hom[:, :, 2] * ray.mean(1)).sum(-1) < 0, -1.0, 1.0)
    plane = _proper6((hom[:, :, :2] * sign[:, None, None]).mT.flatten(1)) @ basis.mT
    R = torch.where(planar[:, None, None], plane, dense).float()
    t = _translation(g, X, R, obs)
    return R, t, ((w > 0).sum(1) >= 6) & (e[:, 1] > 1e-5) & _rotation_valid(R)


@torch.no_grad()
def _metric(g, X, obs):
    """Metric initialization. Predicted depth can never activate an observation."""
    w = obs["weight"]
    V = w.size(1)
    seen = obs["measured"] & (w > 0)
    ym = obs["world"]
    wm = w * seen
    um = wm.sum(1)
    targets = (ym * wm[..., None]).sum(1) / um[..., None].clamp_min(1e-9)
    if V > 1:
        i, j = torch.triu_indices(V, V, 1, device=w.device)
        ray = obs["ray"]
        p, q = ray[:, i], ray[:, j]
        a, b = g["b"][None, i, None], g["b"][None, j, None]
        cos = (p * q).sum(-1)
        sine2 = (1.0 - cos.square()).clamp_min(0.0)
        x = ((b - a) * p).sum(-1)
        y = ((b - a) * q).sum(-1)
        u = (x - cos * y) / sine2.clamp_min(1e-7)
        v = cos * u - y
        left, right = a + u[..., None] * p, b + v[..., None] * q
        midpoint = (left + right) * 0.5
        ok = (
            (sine2 > 0.000625)
            & (u > 0.02)
            & (v > 0.02)
            & ((left - right).norm(dim=-1) < 0.04 * g["d"])
        )
        for cam in (i, j):
            local = (midpoint - g["b"][None, cam, None]) @ g["Q"][None, cam]
            px = local @ g["K"][None, cam].mT
            residual = px[..., :2] / px[..., 2:].clamp_min(0.01) - obs["uv"][:, cam]
            ok = ok & (px[..., 2] > 0.02) & (residual.norm(dim=-1) < 3.0)
        confidence = w[:, i] * w[:, j] * sine2.sqrt() * ok
        pair = confidence.argmax(1, keepdim=True)
        tri = midpoint.gather(1, pair[..., None].expand(-1, -1, -1, 3)).squeeze(1)
        targets = torch.where((um > 0)[..., None], targets, tri)
        um = torch.where(um > 0, um, confidence.amax(1).sqrt())
    p = um / um.sum(1, keepdim=True).clamp_min(1e-8)
    # Refit around the first consensus, in units of object diameter.
    for i in range(2):
        cx = p @ X
        cy = (targets * p[..., None]).sum(1)
        delta = X[None] - cx[:, None]
        C = (delta * p[..., None]).mT @ (targets - cy[:, None])
        L, S, Vh = torch.linalg.svd(C)
        sign = torch.where(torch.linalg.det(Vh.mT @ L.mT) < 0, -1.0, 1.0)
        Vh[:, 2] = Vh[:, 2] * sign[:, None]
        R = Vh.mT @ L.mT
        u = cy - _mat(R, cx)
        residual = (X @ R.mT + u[:, None] - targets).norm(dim=-1) / g["d"]
        robust = um / (1 + (residual / 0.06).square())
        p = robust / robust.sum(1, keepdim=True).clamp_min(1e-9)
    good = ((um > 0) & (residual < 0.12)).sum(1) >= 6
    return R, u, good & (S[:, 1] > 1e-6 * g["d"].square()) & _rotation_valid(R)


def _residual(g, X, R, u, obs):
    local = (X / g["d"]) @ R.mT
    world = local + u[:, None] / g["d"]
    sight = world[:, None] - g["b"][None, :, None] / g["d"]
    ray = obs["ray"]
    along = (sight * ray).sum(-1, keepdim=True)
    perp = sight - ray * along
    delta = world[:, None] - obs["world"] / g["d"]
    return local, perp, delta, along[..., 0]


def _objective(g, X, R, u, obs):
    _, perp, delta, positive = _residual(g, X, R, u, obs)
    rayerr = torch.log1p((perp / 0.06).square().sum(-1))
    dep = torch.log1p((delta / 0.06).square().sum(-1))
    w = obs["weight"]
    return ((rayerr + dep * obs["measured"] + 10 * (positive <= 0)) * w).sum((1, 2)) / w.sum(
        (1, 2)
    ).clamp_min(1e-8)


def _system(g, X, R, u, obs, robust):
    """Left SO(3) perturbation about the object centre and normalized translation."""
    local, perp, delta, along = _residual(g, X, R, u, obs)
    ray = obs["ray"]
    w = obs["weight"]
    weight = w / w.sum((1, 2), keepdim=True).clamp_min(1e-8)
    eye = torch.eye(3, device=X.device)
    j = torch.cat((-_hat(local), eye.expand(*local.shape, 3)), -1)
    wr = weight / (1 + (perp / robust).square().sum(-1))
    wz = weight * obs["measured"] / (1 + (delta / robust).square().sum(-1))
    # Sum the camera projectors first. The same anchor has the same 3D Jacobian.
    P = (wr + wz).sum(1)[..., None, None] * eye - (
        wr[..., None, None] * ray[..., None] * ray[..., None, :]
    ).sum(1)
    r = (perp * wr[..., None] + delta * wz[..., None]).sum(1)
    H = (j.mT @ P @ j).sum(1)
    direction = (j.mT @ r[..., None]).sum(1)
    active = torch.eye(6, device=X.device).expand_as(H)
    if g["axis"] is not None:
        axis = R @ g["axis"]
        a = F.pad(axis, (0, 3))
        active = active - a[..., None] * a[..., None, :]
        H = active @ H @ active
        direction = active @ direction
    with torch.no_grad():
        eig = torch.linalg.eigvalsh(H)
        observed = eig > eig[:, -1:].clamp_min(1e-6) * 1e-6
        rank = observed.sum(-1)
        condition = eig[:, -1] / eig.masked_fill(~observed, torch.inf).amin(-1).clamp_min(1e-8)
        sufficient = rank >= (5 if g["axis"] is not None else 6)
        span = w.sum(1)
        mean = span @ X / span.sum(-1, keepdim=True).clamp_min(1e-8)
        delta = (X[None] - mean[:, None]) / g["d"]
        var = torch.linalg.eigvalsh(
            (delta.mT @ (delta * span[..., None])) / span.sum(-1)[:, None, None].clamp_min(1e-8)
        )
        count = (span > span.amax(-1, keepdim=True) * 0.01).sum(-1)
        supported = (count >= 6) & (var[:, 1] > 1e-5) & (w.sum((1, 2)) > 1e-6)
        positive = (weight * (along > 0.01)).sum((1, 2)) > 0.70
        ok = supported & positive & sufficient & (condition < 1e6)
    return H, direction, active, ok, rank, condition, count


def _step(g, X, R, u, obs, robust, ctrl=None):
    H, direction, active, ok, rank, condition, count = _system(g, X, R, u, obs, robust)
    eye = torch.eye(6, device=R.device)
    if ctrl is None:
        damping = 0.001
    else:
        damping = 0.001 + 0.015 * ctrl[:, 6, None, None].sigmoid()
    step = -_mat(active, torch.linalg.solve(H + damping * eye, direction).squeeze(-1))
    if ctrl is not None:
        correction = _mat(active, ctrl[:, :6].tanh())
        step = step * (0.5 + ctrl[:, 7:8].sigmoid()) + 0.035 * correction
    rot_cap = 0.45 if ctrl is None else 0.04 + 0.41 * ctrl[:, 8:9].sigmoid()
    shift_cap = 0.30 if ctrl is None else 0.03 + 0.27 * ctrl[:, 9:10].sigmoid()
    step = torch.cat((_limit(step[:, :3], rot_cap), _limit(step[:, 3:], shift_cap)), 1)
    initial = _objective(g, X, R, u, obs)
    cost = initial.detach()
    choice = torch.zeros_like(cost)
    trial = None
    for alpha in (1.0, 0.5):
        rot = _exp(alpha * step[:, :3]) @ R
        pos = u + alpha * g["d"] * step[:, 3:]
        if trial is None:
            trial = (rot, pos)
        with torch.no_grad():
            new = _objective(g, X, rot, pos, obs)
            better = (
                (new < cost)
                & ok
                & (((X @ rot.mT)[..., 2] + pos[:, None, 2]).amin(1) > 0.001)
                & _rotation_valid(rot)
            )
            cost = torch.where(better, new, cost)
            choice = torch.where(better, alpha, choice)
    Rnew = _exp(choice[:, None] * step[:, :3]) @ R
    unew = u + choice[:, None] * g["d"] * step[:, 3:]
    return (
        Rnew,
        unew,
        dict(
            pre=initial,
            post=cost,
            alpha=choice,
            rank=rank,
            condition=condition,
            count=count,
            observable=ok,
            trial_R=trial[0],
            trial_u=trial[1],
        ),
    )


def _safe_pose(g, X, R, u, obs):
    with torch.no_grad():
        _, _, _, ok, _, _, count = _system(g, X, R, u, obs, 0.25)
        pix, xyz = _project(g, X, R, u)
        # Check apparent angular support in a single active camera at a time.
        valid = (obs["weight"] > 0) & (xyz[..., 2] > 0.02)

        def span(x):
            avg = (valid[..., None] * x).sum(2) / valid.sum(2)[..., None].clamp_min(1)
            return (
                ((x - avg[:, :, None]).square().sum(-1) * valid)
                .sum(-1)
                .div(valid.sum(2).clamp_min(1))
                .sqrt()
            )

        a, b = span(pix), span(obs["uv"])
        consistent = (
            (torch.minimum(a, b) > 0.75) & (a > 0.08 * b) & (b > 0.08 * a) & (valid.sum(2) >= 3)
        )
        positive = ((g["X"] @ R.mT)[..., 2] + u[:, None, 2]).amin(-1) > 0.001
        return ok & consistent.any(-1) & positive & _rotation_valid(R) & u.isfinite().all(1), count


@torch.no_grad()
def _dedup(g, R, u, valid, scores):
    """Compare to retained representatives only, respecting off-origin symmetries."""
    cov = g["X"].T @ g["X"] / len(g["X"])
    sym = g["sym"]
    Rs = R[:, None] @ sym[None, :, :3, :3]
    us = _origin(g, R, u)[:, None] + _mat(R[:, None], sym[None, :, :3, 3]) + Rs @ g["center"]
    delta = R[:, None, None] - Rs[None]
    distance = (u[:, None, None] - us[None]).square().sum(-1) + (delta @ cov * delta).sum((-1, -2))
    near = distance.amin(-1) < (0.02 * g["d"]).square()
    keep = valid.clone()
    order = scores.masked_fill(~valid, -1.0).argsort(dim=0, descending=True, stable=True)
    index = torch.arange(len(R), device=R.device)
    for i in order.unbind():
        keep = keep & ~(near[i] & keep[i] & (index != i))
    return keep


def _context(bank, x, g, f):
    search = bank["local"]["search"]
    query = search.anchor(F.layer_norm(f["surface"][512:1024].float(), (768,)))
    maps = [search.img8(f["p8"]), search.img4(f["p4"]), search.img2(f["p2"])]
    g["maps"] = [
        (f[k], m, q)
        for k, m, q in zip(("p8", "p4", "p2"), maps, query.split((128, 64, 64), -1), strict=True)
    ]
    mask = g["mask"].float()
    dx = F.pad((mask[:, :, :, 2:] - mask[:, :, :, :-2]) * 0.5, (1, 1, 0, 0))
    dy = F.pad((mask[:, :, 2:] - mask[:, :, :-2]) * 0.5, (0, 0, 1, 1))
    z = g["z"]
    edge = (F.max_pool2d(z, 3, 1, 1) + F.max_pool2d(-z, 3, 1, 1)) < (0.005 + 0.005 * z.square())
    g["sensor"] = torch.cat((mask, dx, dy, z, edge.float(), g["usable"].float()), 1)


def _render(x, g, R, u):
    from .rendering import render_poses

    with torch.no_grad(), torch.autocast(R.device.type, enabled=False):
        return render_poses(x, R, _origin(g, R, u), side=96)


def _outline(zbuf, g):
    def rim(m):
        return F.max_pool2d(m, 3, 1, 1) + F.max_pool2d(-m, 3, 1, 1)

    def ratio(a, b):
        return a.sum((-1, -2)) / b.sum((-1, -2)).clamp_min(1.0)

    silhouette = (zbuf > 0).float()
    mask = F.interpolate(g["mask"].float(), size=zbuf.shape[-2:], mode="nearest-exact")[:, 0][None]
    z = F.interpolate(g["z"], size=zbuf.shape[-2:], mode="nearest-exact")[:, 0][None]
    occluded = (z > 0.02) & (zbuf > z + 0.005 + 0.02 * g["d"])
    available = F.interpolate(g["usable"].float(), size=zbuf.shape[-2:], mode="nearest-exact")[
        :, 0
    ][None]
    m = mask * available
    a, b = rim(silhouette) * ~occluded * available, rim(m)
    prec = ratio(a * F.max_pool2d(b, 3, 1, 1), a)
    recall = ratio(b * F.max_pool2d(a, 3, 1, 1), b)
    support = silhouette * available * ~occluded
    iou = ratio(m * support, torch.maximum(m, support))
    return torch.stack((prec, recall, iou), -1)


def _raster_at(zbuf, uv, side):
    h, w = zbuf.shape[-2:]
    px = (uv + 0.5) * uv.new_tensor([w / side, h / side])
    a, b = px.long().unbind(-1)
    keys = b.clamp(0, h - 1) * w + a.clamp(0, w - 1)
    return zbuf.flatten(2).gather(-1, keys)


def _local(g, R, u, zbuf, phase):
    """Read fresh image evidence, not proposal peaks. Restrict to one local mode."""
    verify = phase == 3
    ids = slice(768, 1024) if verify else slice(512, 768)
    offset = 256 if verify else 0
    X = g["X"][ids]
    uv, xyz = _project(g, X, R, u)
    side = g["side"]
    normals = (g["n"][ids] @ R.mT)[:, None] @ g["Q"][None]
    with torch.no_grad():
        front = _raster_at(zbuf, uv, side)
        real = xyz[..., 2]
        tol = 0.018 * g["d"] + real.clamp_min(0) * side / 96 / g["K"][None, :, 0, 0, None] * 1.5
        visible = (front > 0.01) & (real > 0.015) & ((real - front).abs() < tol)
        visible = visible & (uv >= 0).all(-1) & (uv < side).all(-1) & (g["w"][None, :, None] > 1e-4)
        if verify:
            shift = torch.zeros_like(uv)
        else:
            _, key, query = g["maps"][phase]
            stride = (8, 4, 2)[phase]
            o = torch.arange(-1, 2, device=uv.device).float()
            shifts = torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2) * stride
            win = uv[..., None, :] + shifts
            support = _sample(g["mask"], win, side, "nearest")[..., 0] > 0.5
            local = _unit(_sample(key, win, side))
            score = (local * _unit(query[:256].float())[None, None, :, None]).sum(-1)
            score = score - 0.04 * (shifts / stride).square().sum(-1)
            shift = (
                shifts[score.masked_fill(~support, -1e4).argmax(-1)] * support.any(-1)[..., None]
            )
    point = uv + shift
    m, dx, dy, z, smooth, usable = _sample(g["sensor"], point, side, "nearest").unbind(-1)
    measured = (smooth > 0.5) & (z > 0.02)
    gap = (xyz[..., 2] - z) / g["d"]
    occ = measured & (gap > 0.06)
    free = measured & (gap < -0.06)
    visible = visible & (usable > 0.5)
    keep = visible & ~occ & (m > 0.5)
    angle = (-normals * _unit(xyz)).sum(-1)
    outline = _outline(zbuf, g)
    rays, lift = _rays(g, point)
    feat = []
    similarity = []
    for fmap, key, q in g["maps"]:
        feat.append(_sample(fmap, point, side))
        sample = _unit(_sample(key, point, side))
        similarity.append((sample * _unit(q[offset : offset + 256].float())[None, None]).sum(-1))
    sim = torch.stack(similarity, -1)
    confidence = g["w"][None, :, None]
    gain = confidence * keep * torch.sigmoid(3 * sim.mean(-1)) * (0.2 + 0.8 * angle.clamp(0, 1))
    gain = gain * torch.where(free, 0.08, 1.0)
    weight = gain * _distinct(point, gain, side)
    position = (X / g["d"])[None, None].expand_as(xyz)
    extra = outline[:, :, None].expand_as(xyz)
    flags = torch.stack(
        (
            visible.float(),
            m,
            dx,
            dy,
            (xyz[..., 2] / g["d"]).asinh(),
            gap * measured,
            measured.float(),
            occ.float(),
            free.float(),
            angle,
            confidence.expand_as(m),
            torch.full_like(m, phase / 3),
        ),
        -1,
    )
    raw = torch.cat(
        (uv / side, shift / 8, position, normals, rays, sim, flags, extra, keep.float()[..., None]),
        -1,
    ).clamp(-6, 6)
    # 2+2+3+3+3+3+12+3+1 = 32. A bounded copy preserves precision near zero.
    attrs = torch.cat((raw, (raw * 3).tanh()), -1)
    with_bg = confidence * visible * torch.where(occ, 0.1, 1.0)
    zobs = dict(
        ray=rays,
        world=g["b"][None, :, None] + lift * z[..., None],
        measured=measured & keep & ~free,
        weight=weight,
        uv=point,
    )
    return torch.cat([*feat, attrs], -1), zobs, with_bg, outline


def _pool_views(m, raw, vis):
    # Aggregate each predicted surface anchor over cameras only after sampling.
    row = (raw * vis[..., None]).sum(1) / vis.sum(1).clamp_min(0.01)[..., None]
    camera = (raw * vis[..., None]).sum(2) / vis.sum(2).clamp_min(0.01)[..., None]
    return m(row), m(camera)


def _attend(layers, x, valid, context=None):
    # Keep a zero key for an entirely unobserved row.
    safe = valid.clone()
    safe[:, 0] |= ~valid.any(-1)
    for layer in layers:
        x = layer(x, context, ~safe)
    return x


def _refine_blocks(m, tokens, cameras, vis, surface):
    rows = vis.sum(1) > 0
    views = vis.sum(2) > 0
    tokens = tokens + surface[None].to(tokens)
    hidden = _attend(m["surface"], tokens * rows[..., None], rows)
    rig = _attend(m["rig"], cameras * views[..., None], views)
    aligned = _attend(m["alignment"], hidden, views, rig)
    precision = m["precision"](aligned).float()
    vector = (aligned * rows[..., None]).sum(1) / rows.sum(1, keepdim=True).clamp_min(1)
    return m["twist"](vector).float(), precision


def _verify(m, g, f, R, u, zbuf, initial_valid, history):
    with torch.autocast(R.device.type, enabled=False):
        raw, obs, vis, outline = _local(g, R, u, zbuf, 3)
        support = obs["weight"] > 0
        count = support.any(1).sum(-1)
        consistency = outline.mean(-1)
        witness = obs["weight"].sum(-1) / 256
        # Fresh verification also sees how stable the three update rounds were.
        stability = history.mean(-1)
        desc = torch.stack((count / 256.0, consistency.mean(-1), witness.mean(-1), stability), 1)
    tokens, camera = _pool_views(m["evidence"], raw, vis)
    # No candidate index or initializer query is passed to this stage.
    context = torch.cat((tokens + f["surface"][None, 768:1024].to(tokens), camera), 1)
    observed = torch.cat((vis.sum(1) > 0, vis.sum(2) > 0), 1)
    context = context * observed[..., None]
    context[:, :, :4] = context[:, :, :4] + desc[:, None].to(context)
    evidence = _attend(m["pool"], context, observed)
    value = (evidence * observed[..., None]).sum(1) / observed.sum(-1, keepdim=True).clamp_min(1)
    with torch.no_grad(), torch.autocast(R.device.type, enabled=False):
        proper = _rotation_valid(R.float()) & (
            ((g["X"] @ R.float().mT)[..., 2] + u[:, None, 2].float()).amin(-1) > 0.001
        )
        feasible = initial_valid & proper & (count >= 3)
    hidden = _attend(m["compare"], (value * feasible[:, None])[None], feasible[None])[0]
    scores = m["hit"](hidden).float()
    pooled = (hidden * feasible[:, None]).sum(0) / feasible.sum().clamp_min(1)
    quality = m["usable"](pooled).float()
    with torch.autocast(R.device.type, enabled=False):
        bins = scores[:, :30].unflatten(1, (3, 10))
        # Increasing acceptance thresholds imply non-decreasing probabilities.
        increments = F.softplus(bins[..., 1:]) * 0.35
        bins = bins[..., :1] - 1.0 + F.pad(increments.cumsum(-1), (1, 0))
        conditional = scores[:, 31]
        logit = scores[:, 30] + conditional
        p = logit.sigmoid() * feasible
        prob = bins.sigmoid() * feasible[:, None, None]
        bop24 = prob[:, (0, 2)].mean((1, 2))
        mm = prob[:, 1].mean(-1)
        keep = _dedup(g, R, u, feasible, p)
        primary = p.masked_fill(~keep, -1.0)
        ties = keep & (primary == primary.max())
        selected = bop24.masked_fill(~ties, -1.0).argmax()
        any_valid = keep.any()
        return dict(
            R=R,
            t=_origin(g, R, u),
            valid=keep,
            score=bop24 * keep,
            p_hit=p * keep,
            selected=selected,
            p_usable=quality[0].sigmoid() * any_valid,
            p_any=quality[1].sigmoid() * any_valid,
            mode_probs=conditional.masked_fill(~keep, -1e4).softmax(-1) * keep,
            bop25_mm_score=mm * keep,
            quality_logit=logit,
            bop_logits=bins,
            threshold_prob=prob * keep[:, None, None],
            ranking_logit=conditional,
            raw_valid=feasible,
            usable_logit=quality,
            centroid=u,
            visible_support=count,
            outline=outline,
            view_support=witness,
            rejection=torch.stack((~g["mask"].any(), ~initial_valid.any(), ~any_valid)),
        )
