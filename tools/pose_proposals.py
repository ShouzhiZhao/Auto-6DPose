"""Generate 64 learned queries and 64 independent geometric proposals.

Both branches share a three-step pose solver, joint verification and
symmetry-aware suppression. All cameras use the same CAD role assignment.
"""

import math
import torch
import torch.nn.functional as F
from pose6d import pose_solver as geo
from pose6d.pose_solver import (
    _run,
    _proper6,
    _unit,
    _exp,
    _select,
    _dlt,
    _rotation_valid,
    _step,
    _safe_pose,
    _origin,
    _context,
    _verify,
    _render,
)
from . import surface_roles as roles, geometric_grouping as route
from .joint_refinement import (
    prior as _prior,
    metric as _metric,
    balanced,
    _refine_batch,
)

A = 64
B = route.N
HYP = A + B


def _seed(bank, g, f):
    init = bank["initialization"]
    token = f["token"]
    live = f["valid"].bool() & (g["w"][:, None, None] > 1e-4)
    surface = f["surface"][:512]
    keys = token + surface[None, :, None].to(token) * 0.25
    keys = keys.flatten(0, 2)[None]
    valid = live.flatten()[None]
    keys = torch.cat((keys, torch.zeros_like(keys[:, :1])), 1)
    padding = ~torch.cat((valid, ~valid.any(-1, keepdim=True)), 1)
    query = init["queries"].weight[None]
    for read, self_attn in zip(init["read"], init["interact"], strict=True):
        query = _run(read, query, keys, padding)
        query = _run(self_attn, query.reshape(4, 16, -1)).reshape(1, A, -1)
    query = query[0]
    head = init["seed"](query).float()
    descriptor = init["assignment"](query).float()
    with torch.autocast(token.device.type, enabled=False):
        base, has_depth = _prior(g, f)
        # Deterministic coverage of SO(3) at random initialization. No query index
        # enters the downstream verifier.
        n = torch.arange(A, device=base.device).remainder(16).float()
        angle = n * 2.39996323
        z = 1 - 2 * (n + 0.5) / 16
        s = (1 - z.square()).sqrt()
        axis = torch.stack((angle.cos() * s, angle.sin() * s, z), -1)
        spread = _exp(axis * (n * 1.324717957).sin()[:, None] * math.pi)
        prior = spread[:, :, :2].mT.flatten(1)
        R = _proper6(prior + 0.35 * head[:, :6])
        # Preserve the learned 16-slot frame. Each additional group explores
        # a different half turn around a principal CAD axis, about the centroid.
        # The dyadic products are independent of eigenvector signs.
        with torch.no_grad():
            xyz = g["canonical_X"] / g["d"]
            axes = torch.linalg.eigh(xyz.T @ xyz)[1].T
            eye = torch.eye(3, device=R.device)
            flips = 2 * axes[:, :, None] * axes[:, None, :] - eye
            rotations = torch.cat([eye[None], flips]).repeat_interleave(16, 0)
        R = R @ rotations
        scale = torch.where(has_depth, 0.1, 0.65)
        # Camera-plane centre, log distance and pose confidence must have
        # independent outputs. A negative quality label must never reduce Z.
        delta = F.pad(head[:, 6:8].tanh(), (0, 1))
        u = base * torch.exp(scale * head[:, 8:9].tanh()) + g["d"] * 0.5 * delta
        key = _unit(token.float().unflatten(-1, (3, 256)).mean(-2))
        affinity = (_unit(descriptor) @ key.flatten(0, 2).T).reshape(
            A, *live.shape
        ) * 10
        quality = f["logit"].float().clamp(-24, 24)
        dust = f["null_logit"].float().clamp(-24, 24)
        logits = (affinity + quality).masked_fill(~live[None], -1e4)
        null = dust[None, ..., None].expand(A, -1, -1, -1)
        probs = torch.cat([logits, null], -1).log_softmax(-1)
        return R, u, probs, head[:, 9]


def _initial(g, f, R, u, logp):
    X = g["X"][:512]
    with torch.no_grad():
        obs = _select(g, f, logp, R, u, 1e4)
        Rd, ud, good = _dlt(g, X, obs)
        mode = torch.arange(A, device=X.device) % 16
        metric_ids = mode >= 12
        Rm, um, metric = _metric(g, X, {k: v[metric_ids] for k, v in obs.items()})
        from pose6d.bearing_solver import perspective, bearing_error

        # Compare fits in the camera plane before enforcing the common rigid
        # pose. Planar anchors continue to use the calibrated homography.
        Rp, up, stable = perspective(g, X, obs)
        usep = (
            stable
            & _rotation_valid(Rp)
            & (
                ~good
                | (bearing_error(g, X, Rp, up, obs) < bearing_error(g, X, Rd, ud, obs))
            )
        )
        Rd = torch.where(usep[:, None, None], Rp, Rd)
        ud = torch.where(usep[:, None], up, ud)
        prefer = (mode >= 4) & ((mode % 2 == 0) | (mode >= 12)) & (usep | good)

        def choose(r, t):
            a = bearing_error(g, X, r, t, obs)
            p = bearing_error(g, X, R, u, obs)
            return prefer & (a < p) & (t[:, 2] > 0.01)

        use = choose(Rd, ud)
        metric = metric & (um[:, 2] > 0.01)
        Rc = torch.where(use[:, None, None], Rd, R)
        uc = torch.where(use[:, None], ud, u)
        Rc[metric_ids] = torch.where(metric[:, None, None], Rm, Rc[metric_ids])
        uc[metric_ids] = torch.where(metric[:, None], um, uc[metric_ids])
        source = torch.where(mode < 4, 0, 1)
        source[metric_ids] = torch.where(metric, 2, 1)
        ray = source == 1
        for radius, delta in ((32.0, 0.3), (12.0, 0.15), (6.0, 0.08)):
            selected = _select(g, f, logp, Rc, uc, radius)
            rn, un, _ = _step(g, X, Rc, uc, selected, delta)
            Rc = torch.where(ray[:, None, None], rn, Rc)
            uc = torch.where(ray[:, None], un, uc)
    # Direct priors and metric registrations get fresh support as well. Only
    # evidence from measured Z (never the monocular proxy) is a depth residual.
    direct = source == 0
    Rc = torch.where(direct[:, None, None], R, Rc)
    uc = torch.where(direct[:, None], u, uc)
    obs = _select(g, f, logp, Rc, uc, 4.0)
    rn, un, _ = _step(g, X, Rc, uc, obs, 0.06)
    R = torch.where(direct[:, None, None], Rc, rn)
    u = torch.where(direct[:, None], uc, un)
    valid, count = _safe_pose(g, X, R, u, obs)
    return R, u, valid, source, count


def _verify_all(m, g, f, R, u, zbuf, initial_valid, history, *, dedup=roles._dedup):
    """Share one verifier pass between ranking and final refinement."""
    values = {}

    def capture_hit(h):
        values["hidden"] = h
        return m["hit"](h)

    def capture_views(*args):
        tokens, cameras = geo._pool_views(*args)
        values["camera"] = cameras
        return tokens, cameras

    verify = roles._local(_verify, _pool_views=capture_views, _dedup=dedup)
    out = verify(
        dict(m.items(), hit=capture_hit), g, f, R, u, zbuf, initial_valid, history
    )
    logits = out["quality_logit"]
    keep = out["valid"]
    out["ranking_logit"] = logits
    out["mode_probs"] = (
        logits.masked_fill(~keep, torch.finfo(logits.dtype).min).softmax(-1) * keep
    )
    out["_rank_inputs"] = (values["hidden"], values["camera"], f["p8"], zbuf, g["w"])
    out["_precision_map"] = (f["p2"], values["hidden"], values["camera"])
    return out


def pose(bank, x, features):
    dev = x["points"].device
    with torch.autocast(dev.type, enabled=False):
        g = roles._rig(x, features)
    R0, u0, logp, _ = _seed(bank, g, features)
    with torch.autocast(dev.type, enabled=False):
        left = _initial(g, features, R0, u0, logp)
        right = balanced(g, features)
        R, u, valid, source, count = [
            torch.cat((a, b), 0) for a, b in zip(left, right, strict=True)
        ]
        assert R.shape == (HYP, 3, 3) and u.shape == (HYP, 3)
        initial = R, u, valid, source, count, None
    _context(bank, x, g, features)
    zbuf = _render(x, g, R, u)
    history = []
    for phase in range(3):
        if phase:
            zbuf = _render(x, g, R, u)
        R, u, info = _refine_batch(bank["refinement"], g, features, R, u, zbuf, phase)
        history.append({k: v for k, v in info.items() if not k.startswith("trial")})
    stability = torch.stack([h["alpha"] for h in history], 1)
    final_z = _render(x, g, R, u)
    out = _run(
        _verify_all, bank["verification"], g, features, R, u, final_z, valid, stability
    )
    with torch.autocast(dev.type, enabled=False):
        out.update(
            initial_R=initial[0],
            initial_t=_origin(g, initial[0], initial[1]),
            initial_valid=valid,
            source=source,
            branch=(torch.arange(HYP, device=dev) >= A).long(),
            initial_support=count,
            update_history=history,
            loss=R.new_zeros(()),
            stats={},
        )
    return out
