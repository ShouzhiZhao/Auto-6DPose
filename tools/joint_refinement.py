"""View selection, balanced seeding and guarded RGB-D pose updates."""

import torch
from pose6d import pose_solver as geo
from . import geometric_grouping as route
from .surface_roles import _local as bind


def compact(x):
    """Keep only valid image views, preserving the rig coordinate system."""
    live = x.get("view_valid")
    if live is None:
        return x
    live = live.reshape(-1).bool()
    if not bool(live.any()):
        raise ValueError("Empty input rig")
    if bool(live.all()):
        return x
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
    return x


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


def _refine(m, g, f, R, u, zbuf, phase):
    with torch.autocast(R.device.type, enabled=False):
        raw, obs, visibility, _ = geo._local(g, R, u, zbuf, phase)
    tokens, cameras = geo._pool_views(m["patch"], raw, visibility)
    ctrl, prec = geo._refine_blocks(
        m, tokens, cameras, visibility, f["surface"][512:768]
    )
    with torch.autocast(R.device.type, enabled=False):
        X = g["X"][512:768]
        data = corrected_observations(g, X, R, u, obs, prec, phase)
        # measured is a residual weight here. The proposal/metric solvers that
        # require a boolean measured mask still receive their original inputs.
        return geo._step(g, X, R, u, data, (0.18, 0.1, 0.055)[phase], ctrl)


def _refine_batch(m, g, f, R, u, zbuf, phase):
    # Keep the camera-dependent batch size of the shared refinement solver.
    rows = max(16, min(len(R), 256 // len(g["Q"])))
    parts = []
    for i in range(0, len(R), rows):
        s = slice(i, i + rows)
        parts.append(geo._run(_refine, m, g, f, R[s], u[s], zbuf[s], phase))
    return (
        torch.cat([part[0] for part in parts]),
        torch.cat([part[1] for part in parts]),
        {key: torch.cat([part[2][key] for part in parts]) for key in parts[0][2]},
    )
