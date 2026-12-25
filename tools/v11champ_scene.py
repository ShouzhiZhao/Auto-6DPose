"""Verify a merged detection set against a single RGB-D observation.

This module changes only confidence. Image evidence is restricted to
unoccluded model surfaces. Competing hypotheses may explain the same
observations only once, including across proposal/augmentation branches.
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from pose6d import v11f_render as render

EDGE = 720
TILE = 4
SAMPLES = 3072


def _sensor(frame):
    rgb, depth, k = frame
    h, w = depth.shape[-2:]
    if rgb.shape != (1, 3, h, w) or depth.shape != (1, 1, h, w) or k.shape != (3, 3):
        raise ValueError("Need one registered RGB-D frame")
    rgb, depth, k = rgb.float(), depth.float(), k.float()
    if max(w, h) > EDGE:
        scale = EDGE / max(w, h)
        size = max(1, round(h * scale)), max(1, round(w * scale))
        depth = F.interpolate(depth, size=size, mode="nearest-exact")
        rgb = F.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        factor = k.new_tensor([size[1] / w, size[0] / h])
        k = k.clone()
        k[:2] *= factor[:, None]
        k[:2, 2] += (factor - 1) * 0.5
    z = depth[0, 0]
    z = torch.where(torch.isfinite(z) & (z > 0) & (z != 65535), z, 0.0)
    color = F.avg_pool2d(rgb.nan_to_num().clamp(0, 1), 3, 1, 1, count_include_pad=False)
    return z, color[0].permute(1, 2, 0).contiguous(), k


def _corr(a, b, weight):
    """Per-channel offsets and multiplicative light power are nuisance terms."""
    w = weight[..., None] / weight.sum(1)[:, None, None].clamp_min(1)
    a = a - (a * w).sum(1, keepdim=True)
    b = b - (b * w).sum(1, keepdim=True)
    xy = (a * b * w).sum((1, 2))
    x = (a.square() * w).sum((1, 2))
    y = (b.square() * w).sum((1, 2))
    return xy / ((x + 0.001) * (y + 0.001)).sqrt(), torch.minimum(x, y)


def _texture(template, actual, weights):
    # Correlation of colour and chromaticity. Only surfaces with real
    # contrast in *both* images participate. Do not infer a colour error
    # from absent texture, tiny imprints, or a monochrome camera.
    def chroma(x):
        m = x.mean(2, keepdim=True)
        return (x - m) / (0.20 + m)

    brightness, va = _corr(template, actual, weights)
    ac, bc = chroma(template), chroma(actual)
    hue, vb = _corr(ac, bc, weights)
    chroma_conf = vb / (vb + 0.022)
    corr = brightness + (0.55 * chroma_conf) * (hue - brightness)
    stable = ((va - 0.003) / 0.035).clamp(0, 1) * ((vb - 0.001) / 0.020).clamp(0, 1)
    return corr, stable


def _appearance(projected, faces, tex, ix, color, weights):
    n, h, w = weights.shape
    if not tex or (
        "vertex_rgb" not in tex and not ("uv_map" in tex and "texture" in tex)
    ):
        return weights.new_zeros(n), weights.new_zeros(n)
    # Deterministic stratified sample. Never read a texture across an
    # unknown or occluding boundary just because it is inside the silhouette.
    near = weights > 0.05
    interior = near & (F.avg_pool2d(near.float(), 3, 1, 1) > 0.82)
    cdf = interior.flatten(1).cumsum(1, dtype=torch.int32)
    count = cdf[:, -1]
    goal = (
        torch.arange(SAMPLES, device=ix.device, dtype=torch.float32) + 0.5
    ) / SAMPLES
    ranks = (count[:, None] * goal).floor().int() + 1
    loc = torch.searchsorted(cdf, ranks).clamp_max(h * w - 1)
    v, u = loc // w, loc % w
    batch = torch.arange(n, device=ix.device)[:, None]
    tri = faces[ix[batch, v, u].long().clamp_min(0)].long()
    points = projected[batch[..., None], tri]
    bary = render.barycentric(points, tri, u, v)
    model = render._color(tex, tri, bary).nan_to_num().clamp(0, 1)
    obs = color[v, u]
    weight = weights[batch, v, u] * (count[:, None] > 0)
    # Require the appearance signal to repeat on two disjoint spatial
    # parities. A bright patch of background cannot decide the whole pose.
    parity = ((v // 6 + u // 6) % 2) == 0
    a, c = _texture(model, obs, weight * parity)
    b, d = _texture(model, obs, weight * (~parity))
    trust = torch.minimum(c, d) * ((count - 60.0) / 260.0).clamp(0, 1)
    trust *= (1 - (a - b).abs()).clamp(0, 1)
    return 0.5 * (a + b), trust


def _geometry(model, z):
    # Noise in mm. Free space contradicts a pose; a nearer surface is
    # an occluder and contributes no penalty to the hidden portion.
    sigma = (1.65 + 2.8e-6 * z.square()).clamp(2.0, 7.0)
    dz = (z - model) / sigma
    known = (model > 0) & (z > 0)
    valid = known & (dz >= -3.0)
    weight = valid / (1.0 + (0.70 * dz).square())
    support = weight * (dz.abs() < 3.0)

    def total(x):
        return x.sum((-1, -2))

    visible = total(valid)
    mass = total(support)
    quality = mass / visible.clamp_min(1.0)
    contradiction = total(valid * ((dz - 2.0) * 0.5).clamp(0, 1)) / visible.clamp_min(
        1.0
    )
    reliable = ((visible - 48.0) / 120).clamp(0, 1)
    # Only clear violations of known free space trigger large penalties.
    # A small but well-explained patch can still be a genuine detection.
    penalty = ((contradiction - 0.10) / 0.4).clamp(0, 1) * reliable
    return support, quality, penalty, reliable, mass


def _competition(support, centers, rotation, extent, labels):
    """Observed overlap and a simultaneous object-axis separation check."""
    # Overlap in *observed* inlier mass avoids suppressing an instance
    # behind another, even for nearly coincident silhouette projections.
    f = support.flatten(1)
    dot = f @ f.T
    e = dot.diagonal()
    # Geometric mean balances the two directions of partial occlusion.
    shared = dot / (e[:, None] * e[None, :]).clamp_min(0.01).sqrt()
    delta = centers[None] - centers[:, None]
    separation = ((delta @ rotation).abs() / extent[:, None, :]).amax(-1)
    separation = torch.maximum(separation, separation.T)
    same = labels[:, None] == labels[None, :]
    strength = ((shared - 0.16) / 0.37).clamp(0, 1) * (
        (0.58 - separation) / 0.28
    ).clamp(0, 1)
    strength *= ((dot - 1.0) / 5.0).clamp(0, 1)
    # A neighbouring CAD can be nested. Cross-label competition requires
    # stronger positive agreement than same-CAD near-duplicates.
    strength *= torch.where(same, 1.0, ((shared - 0.4) / 0.28).clamp(0, 1) * 0.80)
    strength.fill_diagonal_(0.0)
    return strength


def _scores(prior, quality, penalty, reliable, mass, similarity, texture, conflict):
    # Zero texture reliability means a missing cue, not a mismatch.
    appearance = texture * ((similarity - 0.40) * 2.65).clamp(-1.6, 1.15)
    geom = (quality - 0.50) * reliable
    shift = appearance + 0.45 * geom * texture - 2.5 * penalty
    # Require measurements before modifying an isolated hypothesis.
    score = prior / (prior + (1.0 - prior) * torch.exp(-shift))
    score = torch.where(shift == 0, prior, score)
    # Greedy ownership by actual supporting surface. Suppressed competitors
    # cannot relay a second suppression to another instance in a chain.
    # Bound the confidence instead of multiplying by a small factor again
    # when a local branch already attenuated the same hypothesis.
    authority = ((mass - 45.0) / 110.0).clamp(0, 1) * ((quality - 0.15) / 0.30).clamp(
        0, 1
    )
    order = score.argsort(descending=True, stable=True)
    active = score.clone()
    rank = order.argsort()
    for pos, i in enumerate(order.unbind()):
        leader = active.index_select(0, i[None])
        original = score.index_select(0, i[None])
        weight = authority.index_select(0, i[None])
        gate = conflict.index_select(0, i[None])[0] * weight
        gate *= ((leader / original.clamp_min(1e-8) - 0.4) / 0.6).clamp(0, 1)
        cap = leader * (1.0 - 0.86 * gate)
        # Only lower surviving scores of observations below this leader.
        # Near-zero scores and ties without a relation remain unchanged.
        lower = (rank > pos) & (gate > 0)
        active = torch.where(lower, torch.minimum(active, cap), active)
    return active, score


@torch.inference_mode()
def apply(frame, db, poses):
    """Re-rank one frame. Preserve the candidate set, poses and input order."""
    out = [dict(v) for v in poses]
    stats = dict(
        total=len(poses), checked=0, textured=0, changed=0, conflicts=0, suppressed=0
    )
    if not poses or frame[1] is None:
        return out, stats
    if len({(g["scene_id"], g["im_id"]) for g in poses}) != 1:
        raise ValueError("Expected one camera observation")
    if not all(math.isfinite(g["score"]) and 0 <= g["score"] <= 1 for g in poses):
        raise ValueError("Invalid confidence")
    # Bound evaluation to the competitive tail, including poses beyond
    # the detection cap that may otherwise be lost to duplicate copies.
    eligible = [i for i, v in enumerate(poses) if v["score"] >= 0.002]
    ids = sorted(
        eligible,
        key=lambda i: (
            -poses[i]["score"],
            poses[i]["obj_id"],
            tuple(poses[i]["t"]),
            tuple(poses[i]["R"]),
        ),
    )[:192]
    if not ids:
        return out, stats
    groups = defaultdict(list)
    for i in ids:
        groups[poses[i]["obj_id"]].append(i)
    order = [j for group in groups.values() for j in group]
    z, col, k = _sensor(frame)
    h, w = z.shape
    R = k.new_tensor([poses[i]["R"] for i in order]).reshape(-1, 3, 3)
    t = k.new_tensor([poses[i]["t"] for i in order])
    labels = torch.tensor([poses[i]["obj_id"] for i in order], device=k.device)
    prior = k.new_tensor([poses[i]["score"] for i in order])
    features = []
    start = 0
    for oid, idx in groups.items():
        p, f, c, tex = db.cad(oid)[0][:4]
        size = (p.amax(0) - p.amin(0)).clamp_min(1e-3)
        step = max(1, min(10, 2_000_000 // len(p)))
        stop = start + len(idx)
        for j in range(start, stop, step):
            block = slice(j, min(j + step, stop))
            projection = render.project(p, R[block], t[block], k[None])
            depth, ix = render.raster(projection, f, max(h, w))
            signal, q, bad, conf, mass = _geometry(depth[:, :h, :w], z)
            corr, trust = _appearance(projection, f, tex, ix[:, :h, :w], col, signal)
            small = F.avg_pool2d(signal, TILE, TILE, ceil_mode=True)
            ctr = t[block] + R[block] @ c
            features.append(
                (small, ctr, size.expand(len(q), 3), q, bad, conf, mass, corr, trust)
            )
        start = stop
    small, ctr, size, q, bad, conf, mass, corr, trust = [
        torch.cat(parts) for parts in zip(*features)
    ]
    conflict = _competition(small, ctr, R, size, labels)
    result, solo = _scores(prior, q, bad, conf, mass, corr, trust, conflict)
    stats.update(
        checked=len(order),
        textured=int((trust > 0.25).sum()),
        conflicts=int((conflict > 0.5).triu(1).sum()),
        suppressed=int((result < solo - 1e-7).sum()),
    )
    for j, value in zip(order, result.tolist(), strict=True):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid scene confidence")
        if abs(value - out[j]["score"]) > 1e-7:
            out[j]["score"] = value
            stats["changed"] += 1
    return out, stats
