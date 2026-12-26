"""Continuous one-axis registration of printed round sidewalls.

The axis and pivot are inferred from the mesh by cad_assets.prepare.
A cylindrical chart is used for a masked circular correlation, followed
by a separate camera-space verification on the original triangle mesh.
All positions, depth measurements and pivots are in millimetres.
"""

from __future__ import annotations

from collections import defaultdict
import math
import torch
import torch.nn.functional as F
from pose6d import rendering as render
from . import scene_verification as scene

WIDTH = 256
HEIGHT = 80
TAU = 2.0 * math.pi


def _basis(rotation):
    """Read the oriented unit axis of one nontrivial proper rotation."""
    skew = rotation - rotation.T
    axis = F.normalize(torch.stack([skew[2, 1], skew[0, 2], skew[1, 0]]), dim=0)
    seed = torch.eye(3, device=axis.device, dtype=axis.dtype)[axis.abs().argmin()]
    x = F.normalize(torch.linalg.cross(axis, seed), dim=0)
    y = torch.linalg.cross(axis, x)
    return torch.stack((x, y, axis), dim=1)


def _coordinates(p, pivot, basis, diameter):
    """Two overlapping charts avoid rasterizing triangles across the seam."""
    x, y, h = ((p - pivot) @ basis).unbind(-1)
    radius = torch.hypot(x, y)
    longitude = torch.stack([torch.atan2(y, x), torch.atan2(-y, -x)])
    extent = (h.amax() - h.amin()).clamp_min(1e-6) * 0.86
    middle = (h.amax() + h.amin()) * 0.5
    u = (longitude / TAU + 0.5) * WIDTH
    v = ((h - middle) / extent + 0.5) * HEIGHT - 0.5
    # The largest radius is the outermost surface in each direction.
    depth = torch.where(longitude.abs() < 0.75 * math.pi, 2 * diameter - radius, 0.0)
    return torch.stack((u, v.expand_as(u), depth), 2), middle, extent


def _atlas(cad):
    p, faces, _, tex, rotations, pivots, diameter = cad
    if (
        len(rotations) < 12
        or not tex
        or ("vertex_rgb" not in tex and not ("uv_map" in tex and "texture" in tex))
    ):
        return None
    pivot = pivots[0]
    basis = _basis(rotations[1])
    proj, middle, extent = _coordinates(p, pivot, basis, diameter)
    depth, idx = render.raster(proj, faces, WIDTH)
    y, x = torch.meshgrid(
        torch.arange(HEIGHT, device=p.device),
        torch.arange(WIDTH, device=p.device),
        indexing="ij",
    )
    side = ((x - WIDTH // 2).abs() > WIDTH // 4).long()
    u = (x + side * (WIDTH // 2)) % WIDTH
    labels = idx[side, y, u].long()
    tri = faces[labels.clamp_min(0)].long()
    xyz = proj[side[..., None], tri]
    bary = render.barycentric(xyz, tri, u, y)
    rgb = render._color(tex, tri, bary).nan_to_num().clamp(0, 1)
    radii = 2 * diameter - depth[side, y, u]
    radius = radii.median(1, keepdim=True).values
    # Reject rings on handles, annular gaps or inconsistent reconstructions.
    valid = (
        (labels >= 0)
        & (radius > 0.03 * diameter)
        & ((radii - radius).abs() < 0.085 * radius)
    )
    complete = valid.float().mean(1, keepdim=True) > 0.958
    good = valid & complete
    if int(good.sum()) < HEIGHT * WIDTH // 3:
        return None
    theta = (x / WIDTH - 0.5) * TAU
    normal = (
        torch.stack((theta.cos(), theta.sin(), torch.zeros_like(theta)), 2) @ basis.T
    )
    axis = basis[:, 2]
    height = ((y + 0.5) / HEIGHT - 0.5) * extent + middle
    pts = pivot + normal * radius[..., None] + height[..., None] * axis
    image = rgb.permute(2, 0, 1)[None]
    signal = _contrast(image, good[None, None].float())
    if float(signal.square().mean()) < 0.0003:
        return None
    return pts, normal, good, signal, axis, pivot


def _observe(chart, color, depth, K, R, t):
    """Sample the sensor on physical surface rings. Ignore occluded samples."""
    pts, normal, good, _, _, _ = chart
    xyz = (pts.flatten(0, 1) @ R.mT + t[:, None, :]).view(len(t), HEIGHT, WIDTH, 3)
    facing = (
        (normal.flatten(0, 1) @ R.mT).reshape_as(xyz) * -F.normalize(xyz, dim=3)
    ).sum(-1)
    pixel = xyz @ K.T
    z = pixel[..., 2]
    uv = pixel[..., :2] / z[..., None].clamp_min(0.01)
    H, W = depth.shape
    grid = (uv + 0.5) * K.new_tensor([2 / W, 2 / H]) - 1
    obs = F.grid_sample(
        color.permute(2, 0, 1)[None].expand(len(t), -1, -1, -1),
        grid,
        align_corners=False,
    )
    measured = F.grid_sample(
        depth[None, None].expand(len(t), 1, -1, -1),
        grid,
        mode="nearest",
        align_corners=False,
    )[:, 0]
    noise = (1.65 + 0.0000028 * measured.square()).clamp(2.0, 7.0)
    gap = (measured - z) / noise
    live = good[None] & (measured > 0) & (z > 0) & (gap.abs() < 3.0)
    trust = live * ((facing - 0.18) / 0.62).clamp(0, 1) / (1.0 + (0.6 * gap).square())
    return obs, trust[:, None]


def _blur(x, width):
    return F.avg_pool2d(
        F.pad(x, (width // 2, width // 2, 0, 0), mode="circular"), (1, width), stride=1
    )


def _contrast(image, mask):
    """Remove smooth lighting on each ring, preserving angular markings."""
    level = image.mean(1, keepdim=True)
    x = torch.cat([image, (image - level) / (0.2 + level)], dim=1)

    def smooth(size):
        return _blur(x * mask, size) / _blur(mask, size).clamp_min(0.025)

    low = smooth(5)
    high = smooth(55)
    return torch.where(mask > 0, (low - high).clamp(-0.6, 0.6), 0.0)


def _correlation(template, obs, mask):
    """Correlate I(phi) with T(phi - theta) on the observed subset of each ring."""

    # The denominator follows candidate orientation, so aligning a printed
    # mark to a missing pixel is never rewarded with the full-template norm.
    def xcorr(a, b):
        prod = torch.fft.rfft(a) * torch.fft.rfft(b).conj()
        return torch.fft.irfft(prod.sum(1), n=WIDTH)

    x = obs * mask
    numerator = xcorr(x, template)
    projected = xcorr(mask, template.square().sum(1, keepdim=True))
    measured = (x * obs).sum((1, 3))[:, :, None]
    mass = mask.sum((1, 3))[:, :, None]
    # Alternating bands permit checking support on non-identical regions.
    parity = (torch.arange(HEIGHT, device=obs.device) // 6) % 2
    gate = torch.stack([parity == 0, parity != 0]).to(obs.dtype)

    def pool(v):
        return gate @ v

    n = pool(numerator)
    a = pool(measured)
    b = pool(projected).clamp_min(0)
    s = pool(mass)
    penalty = 0.003 * s + 1.0
    norm = ((a + penalty) * (b + penalty)).sqrt()
    score = n / norm
    return score, s.squeeze(2)


def _propose(scores, mass, periods):
    """Require angular agreement of independent height bands. Refine a peak continuously."""
    bins = torch.arange(WIDTH, device=scores.device)
    theta = bins * TAU / WIDTH

    def distance(angle):
        return (angle[:, None] + periods[None]).cos().amax(1).clamp(-1, 1).acos()

    gap = distance(theta)
    # Apply a mild prior around the already aligned phase.
    merit = scores.mean(1) - 0.18 * (scores[:, 0] - scores[:, 1]).abs()
    penalized = merit - 0.035 * (gap / 0.5).square().clamp_max(1.0)
    b = penalized.argmax(1)
    i = torch.arange(len(b), device=b.device)
    before = merit[i, (b - 1) % WIDTH]
    peak = merit[i, b]
    after = merit[i, (b + 1) % WIDTH]
    fraction = 0.5 * (after - before) / (2 * peak - after - before).clamp_min(1e-6)
    angle = (b + fraction.clamp(-0.5, 0.5)) * TAU / WIDTH
    # Choose an equivalent representative near the supplied pose.
    choices = angle[:, None] + periods[None]
    angle = choices[i, choices.cos().argmax(1)]
    angle = torch.atan2(angle.sin(), angle.cos())
    distant = gap[(bins[None] - b[:, None]) % WIDTH] > 0.28
    margin = peak - merit.masked_fill(~distant, -torch.inf).amax(1)
    gain = scores[i, :, b] - scores[:, :, 0]
    large = angle.abs() > 0.26
    accepted = (mass.amin(1) > 55) & (peak > 0.19) & (angle.abs() > 0.006)
    accepted &= torch.where(
        large,
        (peak > 0.33)
        & (margin > 0.025)
        & (gain.amin(1) > 0.045)
        & (gain.mean(1) > 0.11),
        (gain.amin(1) > -0.008) & (gain.mean(1) > 0.005),
    )
    # Damp small changes when both the original and the fitted phase are credible.
    return torch.where(large, angle, 0.8 * angle), accepted, large


def _spin(rotation, translation, axis, pivot, angle):
    x, y, z = axis.unbind()
    o = torch.zeros_like(x)
    A = torch.stack([o, -z, y, z, o, -x, -y, x, o]).view(3, 3)
    theta = angle[:, None, None]
    G = (
        torch.eye(3, device=rotation.device, dtype=rotation.dtype)
        + theta.sin() * A
        + (1 - theta.cos()) * (A @ A)
    )
    new = rotation @ G
    return new, translation + (rotation - new) @ pivot


def _periods(group, axis, pivot, diameter):
    s = group.to(axis)
    a = s[:, :3, :3]
    dp = (a @ pivot + s[:, :3, 3] - pivot).norm(dim=-1)
    same = ((a @ axis) * axis).sum(-1) > 0.999
    choice = same & (dp < 0.03 * diameter)
    k = a - a.mT
    v = torch.stack([k[:, 2, 1], k[:, 0, 2], k[:, 1, 0]], 1) @ axis
    angle = torch.atan2(v, a.diagonal(dim1=1, dim2=2).sum(1) - 1)
    return torch.cat((angle.new_zeros(1), angle[choice]))


def _verify(cad, z, color, k, R, t, rot, shift, large):
    """Check the full CAD and its appearance at the proposed continuous phase."""
    p, f, _, tex = cad[:4]
    n = len(t)
    h, w = z.shape
    xyz = render.project(p, torch.cat((R, rot)), torch.cat((t, shift)), k[None])
    depth, ix = render.raster(xyz, f, max(h, w))
    depth = depth[:, :h, :w]
    support, quality, bad, _, mass = scene._geometry(depth, z)
    a, b = support.chunk(2)
    shared = (a * b).sqrt()
    corr, trust = scene._appearance(
        xyz, f, tex, ix[:, :h, :w], color, torch.cat((shared, shared))
    )
    gain = corr[n:] - corr[:n]
    shape = depth > 0
    common = (shape[:n] & shape[n:]).sum((1, 2))
    union = (shape[:n] | shape[n:]).sum((1, 2))
    safe = (
        (common > 0.88 * union)
        & (mass[n:] > 0.91 * mass[:n])
        & (quality[n:] >= quality[:n] - 0.048)
    )
    safe &= (bad[n:] <= bad[:n] + 0.032) & (shared.sum((1, 2)) >= 64)
    # Significant basin changes need a decisive agreement in screen space.
    reliable = (trust[n:] > 0.10) & (trust[:n] > 0.05)
    return (
        safe
        & reliable
        & torch.where(large, (gain > 0.028) & (corr[n:] > 0.24), gain > -0.002)
    )


@torch.inference_mode()
def apply(frame, db, poses):
    """Original-camera mm, no changes to scores, CAD labels or ordering."""
    out = [dict(r) for r in poses]
    stats = dict(total=len(poses), round_candidates=0, proposed=0, changed=0, large=0)
    if not poses or frame[1] is None:
        return out, stats
    if len({(r["scene_id"], r["im_id"]) for r in poses}) != 1:
        raise ValueError("Expected one frame")
    groups = defaultdict(list)
    for j in sorted(range(len(poses)), key=lambda i: -float(poses[i]["score"]))[:96]:
        if poses[j]["score"] >= 0.015:
            groups[poses[j]["obj_id"]].append(j)
    if not groups:
        return out, stats
    z, color, k = scene._sensor(frame)
    for oid, ids in groups.items():
        cad, group, _ = db.cad(oid)
        if len(group) > 16:
            continue
        chart = _atlas(cad)
        if chart is None:
            continue
        axis, pivot = chart[-2:]
        periods = _periods(group, axis, pivot, cad[-1])
        stats["round_candidates"] += len(ids)
        batch = max(1, min(8, 1_500_000 // len(cad[0])))
        for start in range(0, len(ids), batch):
            block = ids[start : start + batch]
            R = k.new_tensor([poses[j]["R"] for j in block]).view(-1, 3, 3)
            t = k.new_tensor([poses[j]["t"] for j in block])
            image, weights = _observe(chart, color, z, k, R, t)
            texture = _contrast(image, weights)
            scores, mass = _correlation(chart[3], texture, weights)
            angle, ok, large = _propose(scores, mass, periods)
            pick = torch.where(ok)[0]
            stats["proposed"] += len(pick)
            if not len(pick):
                continue
            rot, shift = _spin(R[pick], t[pick], axis, pivot, angle[pick])
            accept = _verify(
                cad, z, color, k, R[pick], t[pick], rot, shift, large[pick]
            )
            data = torch.cat(
                [accept[:, None], large[pick, None], rot.flatten(1), shift], 1
            ).tolist()
            for i, (valid, wide, *values) in zip(pick.tolist(), data, strict=True):
                if valid and all(math.isfinite(x) for x in values) and values[-1] > 0:
                    out[block[i]].update(R=values[:9], t=values[9:])
                    stats["changed"] += 1
                    stats["large"] += int(wide)
    return out, stats
