"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import math
import os
import numpy as np
import torch
from torch.nn import functional as F
from pose6d import v11f_render as render

SIDE = 112


def turn(axis, angle):
    """Right-handed rotation about a unit vector."""
    x, y, z = axis
    A = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * A + (1 - math.cos(angle)) * (A @ A)


def lathe(vertices):
    """Find a round sidewall and its axis using robust fits to mid-body rings."""
    p = np.asarray(vertices, dtype=np.float64)
    origin = (p.min(0) + p.max(0)) / 2
    if len(p) < 200:
        return None
    best = None
    for k in range(3):
        B = np.eye(3)[:, [(k + 1) % 3, (k + 2) % 3, k]]
        q = (p - origin) @ B
        height = np.ptp(q[:, 2])
        width = np.ptp(q[:, :2], axis=0)
        if min(width) < 0.85 * max(width) or height < 0.52 * max(width):
            continue
        centers = []
        for z in np.linspace(-0.34, 0.34, 11) * height:
            r = q[np.abs(q[:, 2] - z) < 0.036 * height, :2]
            if len(r) < 28:
                continue
            centers.append([z, *np.quantile(r, [0.02, 0.98], axis=0).mean(0)])
        if len(centers) < 6:
            continue
        h, x, y = np.asarray(centers).T
        slope, center = np.polyfit(h, np.stack((x, y), -1), 1)
        if np.linalg.norm(slope) > 0.15:
            continue
        point = origin + B @ np.r_[center, 0.0]
        n = B @ np.r_[slope, 1.0]
        n /= np.linalg.norm(n)
        dz = (p - point) @ n
        rho = np.linalg.norm(p - point - dz[:, None] * n, axis=1)
        quality = []
        for z in h:
            ring = rho[np.abs(dz - z) < 0.034 * height]
            if len(ring) >= 20:
                lo, hi = np.quantile(ring, [0.23, 0.92])
                quality.append(lo / max(hi, 1e-6))
        if len(quality) < 6:
            continue
        value = np.median(quality)
        if value > 0.935 and (best is None or best[0] < value):
            best = (value, n, point)
    return best


def crop(frame, center, diameter):
    rgb, depth, K = frame
    h, w = depth.shape[-2:]
    a = (K @ center)[:2] / center[2].clamp_min(1)
    scale = (center[2] * (SIDE / (diameter * 1.16))) / K[0, 0]
    scale = scale.clamp(0.075, 4.0)
    mat = K.clone()
    mat[:2] *= scale
    mat[:2, 2] += (SIDE - 1) / 2 - scale * a
    p = (torch.arange(SIDE, device=K.device) - (SIDE - 1) / 2) / scale
    v, u = torch.meshgrid(p, p, indexing="ij")
    grid = (torch.stack((u, v), -1) + a + 0.5) * K.new_tensor([2 / w, 2 / h]) - 1
    color = F.grid_sample(rgb, grid[None], align_corners=False)[0].permute(1, 2, 0)
    z = F.grid_sample(depth, grid[None], mode="nearest", align_corners=False)[0, 0]
    return color, z, mat


def weighted_corr(x, y, weight):
    denom = weight.sum(-1, keepdim=True).clamp_min(1)
    w = weight[..., None] / denom[..., None]
    x = x - (x * w).sum(1, keepdim=True)
    y = y - (y * w).sum(1, keepdim=True)
    vx = (x.square() * w).sum((1, 2))
    vy = (y.square() * w).sum((1, 2))
    xy = (x * y * w).sum((1, 2))
    return xy / ((vx + 0.0006) * (vy + 0.0006)).sqrt(), torch.minimum(vx, vy)


def evidence(model, observed, weight):
    """Brightness and chromaticity correlation plus truncated chromatic residual."""

    def chroma(x):
        return (x - x.mean(-1, keepdim=True)) / (0.22 + x.mean(-1, keepdim=True))

    a, b = chroma(model), chroma(observed)
    rgb, var = weighted_corr(model, observed, weight)
    hue, saturation = weighted_corr(a, b, weight)
    color_weight = 0.56 * saturation / (saturation + 0.012)
    err = (a - b).abs().clamp_max(0.5).mean(-1)
    score = rgb * (1 - color_weight) + hue * color_weight
    err = (err * weight).sum(-1) / weight.sum(-1).clamp_min(1)
    return score, err, var


def solve(cad, frame, R, t):
    p, f, c, tex, A, pivots, d = cad
    rs = R @ A
    ts = t + ((R - rs) @ pivots[..., None]).squeeze(-1)
    rgb, sensor, K = crop(frame, R @ c + t, d)
    uv = render.project(p, rs, ts, K[None])
    z, ix = render.raster(uv, f, SIDE)
    seen = (ix >= 0) & (z > 0)
    valid = seen & (sensor > 0)
    delta = sensor - z
    # Closer layers can be legitimate occluders. Empty space in front of a
    # measured surface is contrary evidence, independent of crop visibility.
    noise = (sensor * 0.0035 + 1.5).clamp(3.0, 7.0)
    visible = valid & (delta > -2.5 * noise)
    support = visible.float() / (1 + (delta / noise).square())
    mass = support.sum((1, 2))
    exposed = visible.sum((1, 2))
    agreement = mass / exposed.clamp_min(1)
    coverage = mass / seen.sum((1, 2)).clamp_min(1)
    confidence = (0.18 + 0.82 * agreement) * (0.45 + 0.55 * coverage.sqrt())
    confidence = torch.where(valid.sum((1, 2)) > 60, confidence, 0.45)
    if not tex:
        return R, t, confidence[0], 0
    v, u = torch.where(valid[0] & (delta[0].abs() < 3.5 * noise))
    if len(u) < 100:
        return R, t, confidence[0], 0
    if len(u) > 2304:
        sub = torch.arange(2304, device=p.device) * len(u) // 2304
        v, u = v[sub], u[sub]
    common = valid[:, v, u] & (delta[:, v, u].abs() < 3.5 * noise[v, u])
    weight = common * (support[:, v, u] * support[0, v, u]).sqrt()
    shape = (seen & seen[:1]).sum((1, 2)) / (seen | seen[:1]).sum((1, 2)).clamp_min(1)
    drift = ((z[:, v, u] - z[0, v, u]).abs().clamp_max(15) * weight).sum(1)
    drift = drift / weight.sum(1).clamp_min(1)
    tri = f[ix[:, v, u].clamp_min(0)]
    loc = uv[torch.arange(len(A), device=p.device)[:, None, None], tri]
    bary = render.barycentric(loc, tri, u, v)
    pred = render._color(tex, tri, bary)
    obs = rgb[v, u][None]
    # Concentrate on the region where two orientations actually differ.
    contrast = (pred - pred[:1]).abs().mean(-1)
    focus = weight * (0.15 + (contrast / 0.12).clamp_max(1))
    corr, err, var = evidence(pred, obs, focus)
    base_corr, base_err, _ = evidence(pred[:1], obs, focus)
    diff = corr - base_corr
    gain = base_err - err
    wide = len(A) > 4
    merit = diff + 1.5 * gain + 0.40 * (confidence - confidence[0])
    strong = (merit > (0.060 if wide else 0.115)) & (corr > 0.24)
    use = (
        strong
        & (diff > 0.026)
        & (gain > -0.004)
        & (var > 0.0028)
        & (shape > 0.86)
        & (drift < 4.0)
        & (common.float().mean(1) > 0.78)
        & (confidence > confidence[0] - 0.045)
        & (weight.sum(1) > 52)
        & (contrast.mul(weight).sum(1) > 2.2)
    )
    choice = (merit * use).argmax()
    q = (
        confidence[choice]
        if os.environ.get("V11V_VARIANT") != "support"
        else confidence[0]
    )
    return rs[choice], ts[choice], q, choice
