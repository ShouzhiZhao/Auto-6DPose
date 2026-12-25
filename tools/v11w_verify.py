"""Single-mask CAD verification for one calibrated RGB-D frame.

All 3D lengths, including the supplied network and ICP translations, are in
millimetres. The caller supplies a valid network selection and the already
computed ICP proposal. No detector, dataset or object identity enters here.
"""

from __future__ import annotations

from functools import lru_cache
import math
from types import SimpleNamespace

import torch

from pose6d import v11f_render as render
from . import v11v_color as color, v11v_refine as texture
from . import v11v_tless as geometry, v11v_tless_turn as turn, v11v_lmo as surface
from .v11f_roles_model import _local

SIDE = 160
_crop = _local(texture.crop, SIDE=SIDE)
# A historical ablation flag must not affect this shared inference path.
_solve = _local(texture.solve, os=SimpleNamespace(environ={}))


@lru_cache(maxsize=48)
def _short_orbit(points, center):
    """Same geometric test as color.cylinder, on device and once per mesh.

    The expanded azimuth grid is private to the second texture comparison.
    The caller's geometry, symmetry table and original rotation grid stay intact.
    """
    xyz = points.float() - center
    for k in range(3):
        p = xyz[:, [(k + 1) % 3, (k + 2) % 3, k]]
        w, h, d = p.amax(0) - p.amin(0)
        if not ((torch.minimum(w, h) >= 0.91 * torch.maximum(w, h)) & (d >= 0.22 * w)):
            continue
        section = p[p[:, 2].abs() < 0.37 * d]
        if len(section) < 300:
            continue
        radius = section[:, :2].norm(dim=1)
        q05, q10, q95 = torch.quantile(radius, p.new_tensor([0.05, 0.10, 0.95]))
        if not (
            (q10 > 0.45 * torch.maximum(w, h))
            & (q95 < 0.54 * torch.minimum(w, h))
            & (q05 > 0.90 * q95)
        ):
            continue
        angles = torch.arange(36, device=p.device, dtype=p.dtype) * (math.pi / 18)
        i, j = (k + 1) % 3, (k + 2) % 3
        axes = torch.eye(3, device=p.device, dtype=p.dtype)
        azimuth = axes.expand(36, 3, 3).clone()
        azimuth[:, i, i] = azimuth[:, j, j] = angles.cos()
        azimuth[:, j, i] = angles.sin()
        azimuth[:, i, j] = -angles.sin()
        reverse = (2 * axes[i] - 1).diag()
        return torch.cat((azimuth, azimuth @ reverse)), center.expand(72, 3)
    return None


@lru_cache(maxsize=48)
def _contrast(values, image):
    """Skip empty, constant, or non-finite model appearance."""
    data = values[0]
    if image:
        data = data[
            :3, :: max(1, data.shape[-2] // 128), :: max(1, data.shape[-1] // 128)
        ]
        data = data.reshape(3, -1)
    else:
        data = data[:, :3].T
    return bool(data.numel() and data.float().std(1, unbiased=False).amax() > 0.026)


def _textured(tex):
    if not tex:
        return False
    if "texture" in tex and "uv_map" in tex:
        return _contrast(tex["texture"], True)
    return "vertex_rgb" in tex and _contrast(tex["vertex_rgb"], False)


def _detail(cad, frame, R, t):
    orbit = _short_orbit(cad[0], cad[2])
    if orbit is not None:
        A, pivots = orbit
        cad = (*cad[:4], A, pivots, cad[-1])
    return color.verify(cad, frame, R, t)


def _equivalence(R, ref, meta):
    """Cosine of the closest annotated equivalent orientation."""
    result = turn._cosine(R, ref)
    if meta.get("symmetries_discrete"):
        group = R.new_tensor(meta["symmetries_discrete"]).reshape(-1, 4, 4)[:, :3, :3]
        result = torch.maximum(result, turn._cosine(R[:, None], ref @ group).amax(1))
    for symmetry in meta.get("symmetries_continuous", ()):
        axis = R.new_tensor(symmetry["axis"])
        result = torch.maximum(result, ((R @ axis) * (ref @ axis)).sum(1))
    return result


def _choices(cad, R, t, q, valid, selected, icp, meta):
    """Incumbent, three rivals, a wider direction, and the supplied ICP fit."""
    center, d = cad[2], cad[-1]
    r0, t0 = R[selected], t[selected]
    gap = ((R - r0) @ center + t - t0).norm(dim=-1)
    cosine = _equivalence(R, r0, meta)
    live = valid & q.isfinite() & t.isfinite().all(-1) & (t[:, 2] > 0)
    live &= R.isfinite().all((1, 2))
    prior = q.masked_fill(~live, -torch.inf)
    prior[selected] = -torch.inf
    top = prior.argsort(descending=True, stable=True)[:3]
    # Also inspect a high-quality, geometrically different basin that may
    # have been crowded out of the top four by near-duplicate predictions.
    away = (cosine < 0.925) & (gap < 0.16 * d)
    distant = prior.masked_fill(~away, -torch.inf) / (1 + (gap / (0.14 * d)).square())
    extra = distant.nan_to_num(nan=-torch.inf).argmax().reshape(1)
    alternatives = torch.cat((top, extra))
    raw = alternatives
    reversal = (turn._cosine(R[raw], r0) < math.cos(math.radians(160))) & (
        cosine[raw] < -0.5
    )
    confident = (
        (q[raw] > 1.05 * q[selected])
        & (q[raw] > 0.08)
        & (gap[raw] <= min(16.0, 0.12 * d))
    )
    distinct = away[raw] & (q[raw] > 0.55 * q[selected]) & (q[raw] > 0.08)
    eligible = live[raw] & (distinct | (confident & reversal))
    eligible[-1] &= (extra[0] != top).all()

    fitted, pos, _, support, slot = icp
    fitted = torch.as_tensor(fitted, device=R.device, dtype=R.dtype).reshape(3, 3)
    pos = torch.as_tensor(pos, device=R.device, dtype=R.dtype).reshape(3)
    support = torch.as_tensor(support, device=R.device, dtype=R.dtype).reshape(())
    j = torch.as_tensor(slot, device=R.device, dtype=torch.long).reshape(())
    safe = j.clamp(0, len(R) - 1)
    drift = (pos - t0 + (fitted - r0) @ center).norm()
    allowed = (
        (j == safe)
        & live[safe]
        & fitted.isfinite().all()
        & pos.isfinite().all()
        & (pos[2] > 0)
        & (drift < 0.16 * d)
        & support.isfinite()
        & (support >= 0.35)
        & (q[safe] > 0.50 * q[selected])
    )
    local = (turn._cosine(fitted, r0) > math.cos(math.radians(10))) & (drift < 0.06 * d)
    ids = torch.cat((selected.reshape(1), raw, safe.reshape(1)))
    keep = torch.cat((valid[selected].reshape(1), eligible, allowed.reshape(1)))
    poses = torch.cat((r0[None], R[raw], fitted[None]))
    shifts = torch.cat((t0[None], t[raw], pos[None]))
    # Never feed an invalid pose (NaNs, behind the camera) to the rasterizer.
    return (
        ids,
        torch.where(keep[:, None, None], poses, r0),
        torch.where(keep[:, None], shifts, t0),
        keep,
        local,
    )


def _depth(model, observation):
    """Depth agreement on visible rays, attenuated by the supported area."""
    seen = model > 0
    valid = seen & (observation > 0)
    diff = observation - model
    scale = (observation * 0.0035 + 1.5).clamp(3.0, 7.0)
    visible = valid & (diff > -2.5 * scale)
    mass = geometry._sum(visible / (1 + (diff / scale).square()))
    agreement = mass / geometry._sum(visible).clamp_min(1)
    coverage = mass / geometry._sum(seen).clamp_min(1)
    value = (0.18 + 0.82 * agreement) * (0.45 + 0.55 * coverage.sqrt())
    return torch.where(geometry._sum(valid) > 60, value, 0.45).clamp(0, 1)


def _pick(evidence, gain, ratio, keep, local):
    """Separate local ICP acceptance from a change of orientation basin."""
    merit, fit, recall, free, edge, count, coverage = evidence.unbind(1)

    def delta(x):
        return x[1:] - x[0]

    safe = (
        (count[1:] >= 96)
        & (coverage[1:] >= 0.16)
        & (count[1:] >= 0.85 * count[0])
        & (delta(free) <= 0.025)
        & (delta(recall) >= -0.035)
        & (delta(edge) >= -0.065)
    )
    # A pose already supported by the sensor gets a higher replacement cost.
    strong = (fit[0] > 0.66) & (free[0] < 0.07) & (recall[0] > 0.47)
    hurdle = torch.where(ratio > 1.05, -0.005, 0.018) + 0.012 * strong
    orientation = (gain > 0) & (delta(merit) > hurdle)
    value = (gain + 0.35 * delta(merit)).masked_fill(~orientation, -torch.inf)
    # A small ICP step needs improvement, not merely a low ICP residual.
    fine = (
        (delta(merit)[-1] > 0.004 + 0.004 * strong)
        & (delta(fit)[-1] > 0.005)
        & (delta(free)[-1] < 0.006)
        & (delta(edge)[-1] > -0.025)
        & (delta(recall)[-1] > -0.012)
        & (ratio[-1] > 0.80)
    )
    value[-1] = torch.where(
        local, delta(merit)[-1].masked_fill(~fine, -torch.inf), value[-1]
    )
    value = value.masked_fill(~(safe & keep[1:] & value.isfinite()), -torch.inf)
    return torch.cat((value.new_zeros(1), value)).argmax()


def _geometry(cad, frame, mask, R, t, quality, valid, selected, icp, meta):
    vertices, faces, center, _, _, _, diameter = cad
    ids, poses, translations, eligible, local = _choices(
        cad, R, t, quality, valid, selected, icp, meta
    )
    image, z, K = frame
    # One frame and one crop for all rivals. The segmentation is only an
    # evidence channel, not an artificial hole in the measured depth.
    patch, obs, matrix = _crop(
        (torch.cat((image, mask[None, None].float()), 1), z, K),
        poses[0] @ center + translations[0],
        diameter,
    )
    gray = patch[..., :3].mean(-1).nan_to_num()
    foreground = patch[..., 3]
    n = len(poses)
    sensor = obs.expand(n, -1, -1)
    model = render.raster(
        render.project(vertices, poses, translations, matrix[None]), faces, SIDE
    )[0]
    evidence = surface._measure(
        model, sensor, gray.expand_as(sensor), foreground.expand_as(sensor)
    )
    edges = geometry._sensor_edges(obs[None], gray[None])
    ratio = quality[ids[1:]] / quality[selected].clamp_min(1.0e-6)
    gain = turn._gain(
        model[:1].expand_as(model[1:]),
        model[1:],
        sensor[1:],
        edges.expand_as(model[1:]),
        ratio.clamp_min(1.0e-6),
    )
    chosen = _pick(evidence, gain, ratio, eligible, local)
    depth = _depth(model, sensor)
    return (
        poses[chosen],
        translations[chosen],
        ids[chosen],
        depth[chosen],
        chosen == n - 1,
        evidence[chosen],
    )


def _result(R, t, q, depth, slot, selected, used_icp, color_changed):
    return dict(
        R=R,
        t=t,
        q=q,
        depth=depth,
        slot=slot,
        used_icp=used_icp,
        switched=slot != selected,
        color_changed=color_changed,
    )


def _verify(cad, frame, mask, R, t, quality, valid, selected, icp, meta):
    dev = R.device
    R, t, quality = R.float(), t.float(), quality.float()
    selected = torch.as_tensor(selected, device=dev, dtype=torch.long).reshape(())
    if not bool(
        (selected >= 0) & (selected < len(R)) & valid[selected.clamp(0, len(R) - 1)]
    ):
        raise ValueError("Need a valid network selection")
    no = selected.new_zeros((), dtype=torch.bool)

    def original():
        return _result(
            R[selected],
            t[selected],
            quality[selected],
            quality.new_tensor(0.45),
            selected,
            selected,
            no,
            no,
        )

    rgb, z, K = frame
    if z is None:
        return original()
    valid_z = z.isfinite() & (z > 0) & (z != 65535)
    n = (mask & valid_z[0, 0]).sum()
    if not bool((n >= 48) & (n >= 0.15 * mask.sum())):
        return original()
    frame = (rgb.float(), torch.where(valid_z, z.float(), 0.0), K.float())
    r, p, slot, depth, fitted, evidence = _geometry(
        cad, frame, mask, R, t, quality, valid, selected, icp, meta
    )
    changed = no
    if _textured(cad[3]) and bool((evidence[5] >= 100) & (evidence[2] > 0.10)):
        # Prevent another instance's print from determining this one's phase.
        observed = (frame[0], frame[1].masked_fill(~mask[None, None], 0.0), frame[2])
        a, b, _, choice = _solve(cad, observed, r, p)
        a, b, detail = _detail(cad, observed, a, b)
        if detail or bool(choice):
            _, obs, k = _crop(frame, r @ cad[2] + p, cad[-1])
            projected = render.project(cad[0], a[None], b[None], k[None])
            model = render.raster(projected, cad[1], SIDE)[0]
            updated = _depth(model, obs[None])[0]
            changed = (
                (updated >= depth - 0.04)
                & (updated > 0.16)
                & a.isfinite().all()
                & b.isfinite().all()
            )
            r = torch.where(changed, a, r)
            p = torch.where(changed, b, p)
            depth = torch.where(changed, updated, depth)
    return _result(r, p, quality[slot], depth, slot, selected, fitted, changed)


@torch.inference_mode()
def verify(cad, frame, mask, R, t, quality, valid, selected, icp, meta):
    """Return CUDA R, t (mm), network q, depth, source slot and decision flags."""
    if R.device.type != "cuda":
        raise ValueError("The pose verifier requires a CUDA worker")
    with torch.cuda.device(R.device), torch.autocast("cuda", enabled=False):
        return _verify(cad, frame, mask, R, t, quality, valid, selected, icp, meta)
