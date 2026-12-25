"""Calibrated multi-camera reprojection refinement. A whole rig shares a single SE(3)."""

from __future__ import annotations
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from pose6d import v11f_pose as geo
from . import v11x_model as xstage, v11y_model as full
from .v11f_roles_model import _local as bind
from . import v11f_assignment as assignment, v11f_dual128_pose as dual


# Preserve the anchor split and loop structure. This changes neither CAD IDs nor architecture.
def compact(x, y=None):
    """Discard whole absent views using input validity only. Keep the rig coordinate system."""
    live = x.get("view_valid")
    if live is None:
        return x, y
    live = live.reshape(-1).bool()
    if not bool(live.any()):
        raise ValueError("Empty input rig")
    if bool(live.all()):
        return x, y
    if y is not None and not bool(live[0]):
        raise ValueError("Supervised input requires an explicit reference camera")
    cams = torch.where(live)[0]
    inputs = {
        "rgb",
        "mask",
        "depth",
        "pixel_valid",
        "view_valid",
        "K",
        "view_to_ref",
        "image_to_crop",
    }
    x = {k: (v.index_select(1, cams) if k in inputs else v) for k, v in x.items()}
    if y is not None:
        per_view = {
            "R",
            "t",
            "K",
            "gt_mask",
            "gt_depth",
            "image_K",
            "image_width",
            "crop_to_image",
            "clean_view_to_ref",
            "points",
            "normals",
            "diameter",
        }
        y = {k: (v.index_select(0, cams) if k in per_view else v) for k, v in y.items()}
        y["view_valid"] = y["view_valid"].index_select(-1, cams)
        y["positive"] = y["positive"] & y["view_valid"].any()
    return x, y


def prior(g, features):
    # A depth value from a camera excluded by the solver must not select
    # metric initialization and suppress the other cameras' RGB priors.
    active = g["w"] > 1.0e-4
    clean = dict(g, w=g["w"] * active, mask=g["mask"] & active[:, None, None, None])
    return geo._prior(clean, features)


def metric(g, X, obs):
    # Disregard a negligible depth vote on anchors with two reliable alternatives.
    # The existing triangulation still tests parallax, cheirality and reprojection.
    if len(g["Q"]) < 3:
        return geo._metric(g, X, obs)
    w = obs["weight"]
    with torch.no_grad():
        strong = (w > 0) & (w >= 0.1 * w.amax(1, keepdim=True))
        supported = strong.sum(1, keepdim=True) >= 2
        keep = obs["measured"] & (~supported | strong)
    return geo._metric(g, X, dict(obs, measured=keep))


def balanced(g, features):
    # A stereo/monocular subset can have no depth. The baseline implicitly
    # removes it from every geometric sample when six other cells have Z.
    route = dual.route

    def collect(gg, grid, groups):
        selected = route._collect(gg, grid, groups)
        v = len(gg["Q"])
        if v < 2:
            return selected
        known = grid["known"].reshape(v, -1).sum(-1)
        available = grid["valid"].reshape(v, -1).sum(-1)
        if not bool((known.sum() >= 6) & ((available >= 6) & (known < 6)).any()):
            return selected
        rgb_grid = route._grid(dict(gg, z=torch.zeros_like(gg["z"])), features)
        bearing = route._collect(
            gg,
            rgb_grid,
            [route._groups(gg, features, rgb_grid, b) for b in (False, True)],
        )
        return {k: torch.cat((t[:48], bearing[k][48:])) for k, t in selected.items()}

    return bind(route.proposals, _collect=collect)(g, features)


_initial = bind(dual._initial, _metric=metric)


def initial_supervised(g, f, R, u, distributions):
    return _initial(g, f, R, u, distributions.solver)


def corrected_observations(g, X, R, u, obs, prec, phase):
    """Use depth only from a validated pixel. Preserve the two-dimensional constraint.

    obs is the output of the original local association. Its measured flag
    certifies the pre-correction depth. If a correction loses support, reuse
    that certified 3D point with a Cauchy weight based on pixel displacement.
    A new valid foreground ray remains useful even when its depth is missing.
    """
    gain = prec.sigmoid()
    delta = prec[:, None, :, :2].tanh() * (2.0, 1.0, 0.5)[phase]
    point = obs["uv"] + delta
    with torch.no_grad():
        # Same sensor channels and visibility envelope as geo._local.
        mask, _, _, z, smooth, usable = geo._sample(
            g["sensor"], point, g["side"], "nearest"
        ).unbind(-1)
        old_z = geo._sample(g["z"], obs["uv"], g["side"], "nearest")[..., 0]
        _, xyz = geo._project(g, X, R, u)
        on_target = (mask > 0.5) & (usable > 0.5)
        tol = 0.06 * g["d"]
        good = (
            on_target
            & (smooth > 0.5)
            & (z > 0.02)
            & ((xyz[..., 2] - z).abs() <= tol)
            & ((old_z - z).abs() <= tol)
        )
        measured = obs["measured"]
        fallback = measured & ~good
        # Use one native crop pixel as the scale of the reliability kernel.
        # This factor gates only depth in _system and _objective. It must not
        # alter the learned precision of the ray or create a learned escape.
        reliability = (1 + delta.square().sum(-1)).reciprocal()
        depth_weight = torch.where(fallback, reliability, measured.float())
    ray, lift = geo._rays(g, point)
    world = g["b"][None, :, None] + lift * z[..., None]
    ray = torch.where((~on_target)[..., None], obs["ray"], ray)
    world = torch.where(fallback[..., None], obs["world"], world)
    sig = 0.25 + gain[:, :, 3] * (3.0, 1.5, 0.75)[phase]
    w = obs["weight"] * gain[:, None, :, 2] / sig[:, None].square()
    w = (
        w
        * torch.where(measured, gain[:, None, :, 4], 1.0)
        * (0.2 + 0.8 * gain[:, None, :, 5])
    )
    return dict(ray=ray, world=world, measured=depth_weight, weight=w)


_original_refine = bind(xstage._refine, corrected_observations=corrected_observations)
_guarded_batch = bind(xstage._refine_batch, _refine=_original_refine)


def pixel_terms(g, X, R, u, obs):
    """Image residual per correspondence and Jacobian wrt additive world displacement/D."""
    local = (X / g["d"]) @ R.mT
    reference = local * g["d"] + u[:, None]
    xyz = (reference[:, None] - g["b"][None, :, None]) @ g["Q"][None]
    ph = xyz @ g["K"][None].mT
    z = ph[..., 2].clamp_min(0.01)
    p = ph[..., :2] / z[..., None]
    residual = (p - obs["uv"]) / g["side"]
    proj = g["K"] @ g["Q"].mT
    proj = proj[None, :, None]
    jac = (proj[..., :2, :] - p[..., None] * proj[..., 2:3, :]) * (
        g["d"] / g["side"] / z
    )[..., None, None]
    delta = (reference[:, None] - obs["world"]) / g["d"]
    return local, residual, jac, delta, xyz[..., 2]


def system(g, X, R, u, obs, robust):
    # The same support/rank safeguards and continuous-symmetry projector
    # as in the signed solver. Work in float32 outside autocast.
    _, _, active, ok, rank, cond, count = geo._system(g, X, R, u, obs, robust)
    local, uv, jac, delta, z = pixel_terms(g, X, R, u, obs)
    w = obs["weight"]
    weight = w / w.sum((1, 2), keepdim=True).clamp_min(1e-8)
    mask = (z > 0.01).float()
    wp = mask * weight / (1 + (uv / obs["radius"]).square().sum(-1))
    wz = mask * weight * obs["z_weight"] / (1 + (delta / obs["tau"]).square().sum(-1))
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    proj = (wp[..., None, None] * (jac.mT @ jac)).sum(1) + wz.sum(1)[
        ..., None, None
    ] * eye
    grad = (wp[..., None] * geo._mat(jac.mT, uv) + wz[..., None] * delta).sum(1)
    J = torch.cat((-geo._hat(local), eye.expand(*local.shape, 3)), -1)
    H = (J.mT @ proj @ J).sum(1)
    direction = (J.mT @ grad[..., None]).sum(1)
    H = active @ H @ active
    direction = active @ direction
    with torch.no_grad():
        good = (weight * mask).sum((1, 2)) > 0.9
    return H, direction, active, ok & good, rank, cond, count


def objective(g, X, R, u, obs):
    uv, xyz = geo._project(g, X, R, u)
    delta = (X @ R.mT + u[:, None])[:, None] - obs["world"]
    a, b = obs["radius"], obs["tau"]
    pixel = a * a * torch.log1p(((uv - obs["uv"]) / (g["side"] * a)).square().sum(-1))
    metric = b * b * torch.log1p((delta / (g["d"] * b)).square().sum(-1))
    w = obs["weight"]
    return ((pixel + obs["z_weight"] * metric + 10 * (xyz[..., 2] <= 0.01)) * w).sum(
        (1, 2)
    ) / w.sum((1, 2)).clamp_min(1.0e-8)


def joint_observations(g, X, R, u, obs, prec, phase):
    data = corrected_observations(g, X, R, u, obs, prec, phase)
    cam = data["ray"] @ g["Q"][None]
    px = cam @ g["K"][None].mT
    uv = px[..., :2] / px[..., 2:].clamp_min(0.001)
    # Nearest reliable native 3-D point in a 3x3 window. Never fill a hole
    # with rendered Z or use an unmeasured neighbouring frame.
    with torch.no_grad():
        off = torch.arange(-1, 2, device=X.device, dtype=torch.float32)
        off = torch.stack(torch.meshgrid(off, off, indexing="xy"), -1).reshape(9, 2)
        coords = uv.detach().round()[..., None, :] + off
        fg, _, _, z, smooth, usable = geo._sample(
            g["sensor"], coords, g["side"], "nearest"
        ).unbind(-1)
        valid = (fg > 0.5) & (smooth > 0.5) & (z > 0.02) & (usable > 0.5)
        q = F.pad(coords, (0, 1), value=1.0) @ (g["Q"] @ g["invK"])[None, :, None].mT
        points = g["b"][None, :, None, None] + q * z[..., None]
        target = (X @ R.mT + u[:, None])[:, None, :, None]
        dist = (points - target).square().sum(-1)
        ds, which = dist.masked_fill(~valid, torch.inf).min(-1)
        pick = points.gather(
            -2, which[..., None, None].expand(-1, -1, -1, 1, 3)
        ).squeeze(-2)
        available = (ds < (0.06 * g["d"]).square()) & (data["measured"] > 0)
        data["world"] = torch.where(available[..., None], pick, data["world"])
        # Downweight the axial residual when a well-conditioned RGB bundle
        # already constrains translation. The aggregate never grows with view count.
        ray = data["ray"]
        w = data["weight"]
        shares = w / w.sum(1, keepdim=True).clamp_min(1e-8)
        direction = (shares[..., None] * ray).sum(1)
        parallax = (1 - direction.square().sum(-1)).clamp(0, 1)
        reduce = (1 + parallax / 0.008).reciprocal()
        zfactor = (0.045 + 0.24 * reduce)[:, None]
        # The consistency scale uses measured metric units with a relative cap.
        tau = (0.0025 / g["d"]).clamp(0.009, 0.04)
        view_mass = w.sum(2)
        m = geo._outline(obs["raster"], g)[..., 2]
        reliability = 0.20 + 0.8 * (m / 0.55).clamp(0, 1)
        stability = torch.where(view_mass > 0, reliability, 0.0)
    data["weight"] = data["weight"] * stability[..., None]
    data.update(
        uv=uv,
        z_weight=zfactor * data["measured"],
        tau=tau,
        radius=(6.0, 3.0, 1.8)[phase] / g["side"],
    )
    return data


_step = bind(geo._step, _system=system, _objective=objective)


def refine(m, g, f, R, u, zbuf, phase):
    if len(g["Q"]) == 1:
        return _original_refine(m, g, f, R, u, zbuf, phase)
    with torch.autocast(R.device.type, enabled=False):
        raw, obs, visibility, _ = geo._local(g, R, u, zbuf, phase)
    tokens, cameras = geo._pool_views(m["patch"], raw, visibility)
    ctrl, prec = geo._refine_blocks(
        m, tokens, cameras, visibility, f["surface"][512:768]
    )
    with torch.autocast(R.device.type, enabled=False):
        X = g["X"][512:768]
        obs["raster"] = zbuf
        data = joint_observations(g, X, R, u, obs, prec, phase)
        return _step(g, X, R, u, data, (0.18, 0.1, 0.055)[phase], ctrl)


def precision_loss(
    y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
):
    old, stats = assignment._loss(
        y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
    )
    logits = out["quality_logit"].float()
    kept = out["valid"]
    with torch.no_grad():
        Rs, us, _ = geo._orbit(y, g["center"])
        e = geo.geometric_errors(
            g["X"],
            g["d"],
            y["image_K"].float().reshape(-1, 3, 3)[0],
            y["image_width"].float().reshape(-1)[0],
            states[-1][0],
            states[-1][1],
            Rs,
            us,
        )
        mm = e["mssd_m"] * 1000
        usable = y["positive"].bool().reshape(()) & g["mask"].any()
        strict = kept & usable & (e["mssd_m"] < 0.1 * g["d"]) & (e["mspd_px"] < 10)
        fine = (mm < 5) & kept & usable
        # One target distribution over symmetry-aware, already-correct poses.
        # Keep most of the uniform target, but differentiate fine alignment.
        utility = -(mm / 4 + e["mspd_px"] / 8).clamp(max=50)
        label = utility.masked_fill(~strict, -1e4).softmax(0) * strict
        winner = out["selected"]
    logp = logits.masked_fill(~kept, -1e4).log_softmax(0)
    uniform = geo._masked(-logp, strict)
    dist = -(logp * label).sum()
    rank_delta = 0.35 * 0.35 * (dist - uniform)
    calibration = (
        F.binary_cross_entropy_with_logits(logits[winner], strict[winner].float())
        * kept.any()
    )
    # Both terms train on unrevealed labels only. No GT enters pose selection.
    stats.update(
        fine_oracle=fine.any().float(),
        fine_selected=fine[winner].float(),
        rank_precision_delta=rank_delta.detach(),
        winner_bce=calibration.detach(),
        winner_brier=(
            (logits[winner].detach().sigmoid() - strict[winner].float()).square()
            * kept.any()
        ),
        fine_multiview=(fine[winner] & (len(g["Q"]) > 1)).float(),
    )
    return old + rank_delta + 0.05 * calibration, stats


_refine_batch = bind(xstage._refine_batch, _refine=refine)


def forward_fn(joint):
    batch = _refine_batch if joint else _guarded_batch
    route = SimpleNamespace(proposals=balanced)
    infer = bind(
        xstage._infer,
        _refine_batch=batch,
        _seed=bind(dual._seed, _prior=prior),
        _initial=_initial,
        route=route,
    )
    supervised = bind(
        xstage._supervised,
        _refine_batch=batch,
        _loss=precision_loss,
        _seed=bind(assignment._seed, _prior=prior),
        _initial=initial_supervised,
        route=route,
    )
    pose = bind(
        xstage.pose, dual=SimpleNamespace(pose=infer), _supervised_pose=supervised
    )
    base = bind(xstage.TrainingModel.forward, dual=SimpleNamespace(pose=pose))

    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        x, y = compact(x, y)
        return base(self, x, y, step=step, draw=draw, audit=audit)

    return forward


class Joint(full.TrainingModel):
    forward = forward_fn(True)


class Rank(full.TrainingModel):
    forward = forward_fn(False)


def load_model(device, payload, *, rehearsal=False, joint=None):
    if joint is None:
        joint = payload["config"].get("joint_pnp", True)
    cls = Joint if joint else Rank
    return bind(full._load, TrainingModel=cls)(device, payload, rehearsal)
