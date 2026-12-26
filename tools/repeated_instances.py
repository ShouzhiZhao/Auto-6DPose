"""Validate the printed appearance and boundaries of repeated detections.

Work on accepted detections, without changing their order, poses or count.
Depth, object coordinates and translations are millimetres throughout.
"""

from __future__ import annotations
import math
from collections import defaultdict

import torch
import torch.nn.functional as F

from . import instance_ownership as ownership
from .scene_verification import _sensor
from .crop_rendering import render_crops

SIDE = 160


def _crop(z, color, k, centers, diameter):
    # Integer sensor samples; ignore everything beyond the observed field.
    uv = centers @ k.T
    xy = uv[:, :2] / uv[:, 2:].clamp_min(1)
    span = diameter * k[:2, :2].abs().sum(1).max() / centers[:, 2].clamp_min(1.0)
    pitch = (span * 1.14 / (SIDE - 10)).ceil().clamp(1, 32).long()
    origin = xy.round().long() - pitch[:, None] * (SIDE // 2)
    matrix = k.expand(len(centers), 3, 3).clone()
    matrix[:, :2, 2] -= origin
    matrix[:, :2] /= pitch[:, None, None]
    grid = (
        origin[:, :, None] + torch.arange(SIDE, device=z.device) * pitch[:, None, None]
    )
    x, y = grid[:, 0, None, :], grid[:, 1, :, None]
    h, w = z.shape
    seen = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    idx = (x + y * w).clamp(0, h * w - 1)
    depth = z.flatten()[idx] * seen
    rgb = color.reshape(-1, 3)[idx].permute(0, 3, 1, 2)
    return matrix, depth, rgb, seen


def _sum(a):
    return a.sum((-1, -2))


def _interior(model, obs, support):
    """Two baselines of signed colour gradients, excluding the rim and occluders."""

    def signal(image):
        mean = image.mean(1, keepdim=True)
        return torch.cat((image, 0.5 * (image - mean) / (0.24 + mean)), 1)

    def blur(x, side):
        return F.avg_pool2d(x, side, 1, side // 2)

    def features(x):
        at = x.roll(1, 2) - x.roll(-1, 2)
        across = x.roll(1, 3) - x.roll(-1, 3)
        return torch.cat((at, across), 1)

    gains = []
    model = signal(model)
    obs = signal(obs)
    for size in (3, 7):
        live = blur((support > 0.06).float(), size + 2) > 0.91
        w = live * support

        def gradient(image):
            x = features(blur(image, size))
            # A small printed mark should matter even on a glossy surface.
            return x / (x.square().sum(1, keepdim=True) + 0.12**2).sqrt()

        a, b = gradient(model), gradient(obs)
        u = _sum(a.square().sum(1) * w)
        v = _sum(b.square().sum(1) * w)
        shared = _sum((a * b).sum(1) * w)
        # Unsupported texture cannot drive a change.
        evidence = (torch.minimum(u, v) / (18.0 + 0.05 * _sum(w))).clamp(0, 1)
        ncc = shared / ((u + 5) * (v + 5)).sqrt()
        gains.append((ncc, evidence))
    (a, c), (b, d) = gains
    return 0.4 * a + 0.6 * b, (0.45 * c + 0.55 * d) * (1.0 - (a - b).abs()).clamp_min(0)


def _silhouette(model, obs, live, sigma, support):
    # Only a jump away from a supported surface can explain a silhouette.
    # Border crops, closer occluders and unknown background cast no vote.
    count = model.new_zeros(len(model))
    agreement = count.clone()
    for axis in (1, 2):
        for direction in (-1, 1):
            far = obs.roll(direction, axis)
            target = model.roll(direction, axis)
            known = live & live.roll(direction, axis) & (obs > 0) & (far > 0)
            directed = ((far - obs - 1.5 * sigma) / (4 * sigma)).clamp(0, 1) * known
            directed[:, 0] = directed[:, -1] = 0
            directed[:, :, 0] = directed[:, :, -1] = 0
            edge = 0.45 * F.max_pool2d(directed, 3, 1, 1) + 0.55 * F.max_pool2d(
                directed, 5, 1, 2
            )
            rim = (model > 0) & ((target <= 0) | (target - model > 3 * sigma))
            weight = rim * known * (far >= obs - 2 * sigma) * support
            weight[:, 0] = weight[:, -1] = 0
            weight[:, :, 0] = weight[:, :, -1] = 0
            count += _sum(weight)
            agreement += _sum(weight * edge)
    return agreement / count.clamp_min(1), ((count - 12) / 60).clamp(0, 1)


def _evidence(model, obs, alb, rgb, live):
    sigma = (1.65 + 2.8e-6 * obs.square()).clamp(2.0, 7.0)
    delta = (obs - model) / sigma
    exposed = (model > 0) & (obs > 0) & (delta >= -3) & live
    support = exposed * (delta.abs() < 3) / (1.0 + (0.6 * delta).square())
    count = _sum(exposed).clamp_min(1)
    mass = _sum(support)
    free = _sum(exposed * ((delta - 2.0) / 3.0).clamp(0, 1)) / count
    consistency = mass / count
    edge, cert = _interior(alb, rgb, support)
    rim, cert_rim = _silhouette(model, obs, live, sigma, support)
    reliable = ((mass - 80) / 320).clamp(0, 1)
    # The CAD print disambiguates poses with nearly identical rendered depth.
    # Require geometric evidence to change a mask with no visible imprint.
    texture = cert * (edge - 0.22) * 2.9
    contour = cert_rim * (rim - 0.40) * 0.85
    metric = (consistency - 0.56) * 0.75 - free * 0.85
    shift = (texture + contour + metric) * reliable
    return shift.clamp(-1.45, 1.25), cert * reliable, consistency


def _verify(z, color, k, cad, R, t):
    p, f, c, tex, _, _, diameter = cad
    size = max(1, min(12, 1_500_000 // len(p)))
    result = []
    for first in range(0, len(t), size):
        sl = slice(first, first + size)
        center = t[sl] + R[sl] @ c
        matrix, obs, rgb, live = _crop(z, color, k, center, diameter)
        albedo, rendered = render_crops(p, f, tex, R[sl], t[sl], matrix, SIDE)
        result.append(
            _evidence(rendered[:, 0], obs, albedo.nan_to_num().clamp(0, 1), rgb, live)
        )
    return [torch.cat(parts) for parts in zip(*result)]


@torch.inference_mode()
def apply(frame, db, poses):
    """Update the confidence of textured objects with multiple distinct copies."""
    out = [dict(r) for r in poses]
    stats = dict(
        total=len(poses), checked=0, groups=0, textured=0, changed=0, suppressed=0
    )
    if not poses or frame[1] is None:
        return out, stats
    if len({(r["scene_id"], r["im_id"]) for r in poses}) != 1:
        raise ValueError("Expected one frame")
    groups = defaultdict(list)
    for i, r in enumerate(poses):
        q = float(r["score"])
        if not math.isfinite(q) or not 0 <= q <= 1:
            raise ValueError("Invalid score")
        if q >= 0.006:
            groups[r["obj_id"]].append(i)
    z, color, k = _sensor(frame)
    for oid, rows in groups.items():
        if sum(poses[i]["score"] > 0.20 for i in rows) < 2:
            continue
        cad = db.cad(oid)[0]
        tex = cad[3]
        if not tex or not (
            "vertex_rgb" in tex or ("uv_map" in tex and "texture" in tex)
        ):
            continue
        ids = sorted(
            rows,
            key=lambda j: (
                -poses[j]["score"],
                tuple(poses[j]["t"]),
                tuple(poses[j]["R"]),
            ),
        )[:144]
        R = k.new_tensor([poses[j]["R"] for j in ids]).reshape(-1, 3, 3)
        t = k.new_tensor([poses[j]["t"] for j in ids])
        score = k.new_tensor([poses[j]["score"] for j in ids])
        center = t + R @ cad[2]
        distinct = (center[:, None] - center[None]).norm(dim=2) > 0.30 * cad[-1]
        confident = score > 0.20
        sites = confident & (distinct & confident[None]).any(1)
        if not sites.any():
            continue
        shift, trust, consistency = _verify(z, color, k, cad, R, t)
        sites = sites & (consistency > 0.4) & (trust > 0.18)
        if not (sites & (distinct & sites[None]).any(1)).any():
            continue
        updated = score / (score + (1 - score) * (-shift).exp())
        stats["checked"] += len(ids)
        stats["groups"] += 1
        stats["textured"] += int((trust > 0.4).sum())
        for j, value in zip(ids, updated.tolist(), strict=True):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid updated score")
            if abs(value - out[j]["score"]) > 1e-7:
                out[j]["score"] = value
    if stats["groups"]:
        # Reassert surface ownership after the print comparison. This uses
        # the full camera and independent measured rays. Other classes stay
        # untouched, including classes without a reliable texture witness.
        eligible = [j for j, r in enumerate(poses) if out[j]["score"] != r["score"]]
        winners = {poses[j]["obj_id"] for j in eligible}
        indexes = [j for j, r in enumerate(poses) if r["obj_id"] in winners]
        revised, log = ownership.apply(frame, db, [out[j] for j in indexes])
        stats["suppressed"] = log["changed"]
        for j, item in zip(indexes, revised, strict=True):
            out[j] = item
    stats["changed"] = sum(
        a["score"] != b["score"] for a, b in zip(poses, out, strict=True)
    )
    return out, stats
