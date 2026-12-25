"""Compare local range profiles of competing rendered shapes in one image.

Two poses must first explain the same measured surface. Only relative depth
changes away from those common rays can decide between them. A nearby
occluder, missing depth or unobservable difference carries no vote. No CAD
alignment, orientation or instance identity is copied between detections.
"""

from __future__ import annotations

from collections import defaultdict
import math
import torch
import torch.nn.functional as F
from pose6d import v11f_render as render

EDGE = 896
MAX_POSES = 96
MAX_PAIRS = 192
SAMPLES = 2048
BATCH = 8


def _ramp(x, lo, hi):
    return ((x - lo) / (hi - lo)).clamp(0, 1)


def _sensor(frame):
    _, depth, k = frame
    if depth.ndim != 4 or depth.shape[:2] != (1, 1) or k.shape != (3, 3):
        raise ValueError("Expected one calibrated range image")
    h, w = depth.shape[-2:]
    k = k.float()
    if max(h, w) > EDGE:
        s = EDGE / max(h, w)
        size = max(1, round(h * s)), max(1, round(w * s))
        depth = F.interpolate(depth.float(), size, mode="nearest-exact")
        k = k.clone()
        factor = k.new_tensor([size[1] / w, size[0] / h])
        k[:2] *= factor[:, None]
        k[:2, 2] += 0.5 * (factor - 1)
    z = depth[0, 0].float()
    return torch.where((z > 0) & (z < 65535), z, 0.0), k


def _render(db, poses, ids, z, k):
    groups = defaultdict(list)
    for j in ids:
        groups[poses[j]["obj_id"]].append(j)
    ordered = [j for group in groups.values() for j in group]
    packet = k.new_tensor(
        [[*poses[j]["R"], *poses[j]["t"], poses[j]["score"]] for j in ordered]
    )
    labels = torch.tensor([poses[j]["obj_id"] for j in ordered], device=k.device)
    h, w = z.shape
    depth = []
    centers = []
    sizes = []
    begin = 0
    for oid, group in groups.items():
        points, faces, c, *_, diameter = db.cad(oid)[0]
        stop = begin + len(group)
        step = max(1, min(10, 1800000 // len(points)))
        for j in range(begin, stop, step):
            items = packet[j : min(j + step, stop)]
            r, t = items[:, :9].reshape(-1, 3, 3), items[:, 9:12]
            projected = render.project(points, r, t, k[None])
            depth.append(render.raster(projected, faces, max(h, w))[0][:, :h, :w])
            centers.append(t + r @ c)
            sizes.extend([diameter] * len(items))
        begin = stop
    return (
        ordered,
        torch.cat(depth),
        torch.cat(centers),
        k.new_tensor(sizes),
        labels,
        packet[:, 12],
    )


def _claims(model, z):
    # Common anchors require depth agreement independently in both renders.
    known = (model > 0) & (z > 0)
    noise = (1.2 + 1.8e-6 * z.square()).clamp(1.6, 6.0)
    d = (z - model) / noise
    exposed = known & (d >= -3.0)
    near = exposed & (d.abs() <= 2.35)

    def count(x):
        return x.sum((-1, -2)).float()

    size = count(model > 0)
    support = count(near)
    visible = count(exposed).clamp_min(1.0)
    free = count(exposed & (d > 3.5)) / visible
    quality = support / visible
    authority = (
        _ramp(support, 48.0, 192.0)
        * _ramp(quality, 0.34, 0.77)
        * _ramp(support / size.clamp_min(1.0), 0.065, 0.25)
    )
    return near, size, quality, free, authority


def _pairs(near, centers, d, labels, q):
    b = F.avg_pool2d(near.float()[:, None], 4, 4, ceil_mode=True).flatten(1)
    cross = b @ b.T
    mass = cross.diagonal()
    # Nested CADs can differ substantially in footprint, yet claim the same
    # pixels. Require both a large fraction of the smaller support and a
    # nontrivial balanced overlap. An independent nearby instance stays safe.
    frac = cross / torch.minimum(mass[:, None], mass[None]).clamp_min(0.1)
    balanced = cross / (mass[:, None] * mass[None]).clamp_min(0.01).sqrt()
    separation = (centers[:, None] - centers[None]).norm(dim=2) / torch.maximum(
        d[:, None], d[None]
    ).clamp_min(1)
    same = labels[:, None] == labels[None]
    eligible = (cross > 3.0) & (frac > 0.44) & (balanced > 0.29)
    eligible &= torch.where(same, separation < 0.19, separation < 0.59)
    hi = torch.maximum(q[:, None], q[None])
    lo = torch.minimum(q[:, None], q[None])
    eligible &= (hi > 0.032) & (lo > 0.012 * hi)
    i, j = torch.where(eligible.triu(1))
    if len(i) > MAX_PAIRS:
        order = (balanced[i, j] * hi[i, j].sqrt() * lo[i, j].pow(0.25)).argsort(
            descending=True, stable=True
        )[:MAX_PAIRS]
        i, j = i[order], j[order]
    return i, j, frac[i, j].clamp(0, 1)


def _profile(depth, anchor, scale):
    """A bounded signed depth step. Missing CAD surface means an opening."""
    step = (depth - anchor) / scale
    return torch.where(
        depth > 0, step / torch.sqrt(1 + step.square()), torch.ones_like(step)
    )


def _contrast(a, b, sensor, common, footprint):
    """Compare relative range at two distances in eight directions.

    Adjacent rays are measured from shared, depth-supported anchors, so a
    constant registration offset does not decide between orientations. A
    model predicting an opening is supported when the physical surface ends;
    a closer foreground measurement is explicitly masked rather than treated
    as evidence for a recess.
    """
    n, h, w = a.shape
    cdf = common.flatten(1).cumsum(1, dtype=torch.int32)
    available = cdf[:, -1]
    count = available.clamp(1, SAMPLES)
    ids = torch.arange(SAMPLES, device=a.device)
    wanted = ((ids[None] + 0.5) * available[:, None] / count[:, None]).floor().int() + 1
    flat = torch.searchsorted(cdf, wanted.contiguous(), out_int32=False).clamp_max(
        h * w - 1
    )
    valid = ids[None] < available[:, None]
    y, x = flat // w, flat % w
    batch = torch.arange(n, device=a.device)[:, None, None]
    center = flat[..., None]
    az = a.flatten(1)[batch, center]
    bz = b.flatten(1)[batch, center]
    oz = sensor.flatten()[center]
    noise = (1.2 + 1.8e-6 * oz.square()).clamp(1.6, 6.0)
    dx = flat.new_tensor([1, 0, -1, 0, 1, -1, 1, -1])
    dy = flat.new_tensor([0, 1, 0, -1, 1, -1, -1, 1])
    radius = (0.045 * footprint.sqrt()).round().long().clamp(2, 9)
    results = []
    for factor in (1, 2):
        r = radius[:, None, None] * factor
        u = x[..., None] + r * dx
        v = y[..., None] + r * dy
        live = valid[..., None] & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        pos = (u + w * v).clamp(0, h * w - 1)
        obs = sensor.flatten()[pos]
        za = a.flatten(1)[batch, pos]
        zb = b.flatten(1)[batch, pos]
        # If neither hypothesis predicts the foreground occluder, its depth
        # cannot distinguish the two hidden shapes. A hole alone is not
        # evidence of free space unless depth behind it was measured.
        live &= (obs > 0) & ((za > 0) | (zb > 0))
        live &= ((za > 0) & (za <= obs + 2.7 * noise)) | (
            (zb > 0) & (zb <= obs + 2.7 * noise)
        )
        scale = 2.4 * noise
        first = _profile(za, az, scale)
        second = _profile(zb, bz, scale)
        measured = _profile(obs, oz, scale)
        delta = (measured - second).abs() - (measured - first).abs()
        diff = (first - second).abs()
        weight = live * _ramp(diff, 0.20, 0.70)
        # Count support by anchor as well as ray. Eight adjacent pixels on
        # one bad contour cannot outvote consistent evidence elsewhere.
        rays = weight.sum(2)
        anchors = (rays > 0).sum(1)
        mass = rays.sum(1)
        value = ((delta * weight).sum(2) / (1.0 + rays)).sum(1)
        margin = value / ((rays / (1.0 + rays)).sum(1) + 6)
        trust = _ramp(anchors.float(), 9.0, 40.0) * _ramp(mass, 16.0, 70.0)
        results.append(margin * trust)
    short, long = results
    signal = torch.minimum(short.abs(), long.abs()) * short.sign()
    return torch.where((short * long > 0) & (available >= 48), signal, 0.0)


def _decide(scores, labels, i, j, overlap, margin, quality, free, authority):
    """Move same-CAD confidence only on a defensible pairwise win."""
    win = torch.where(margin > 0, i, j)
    lose = torch.where(margin > 0, j, i)
    same = labels[win] == labels[lose]
    credible = authority[win] * _ramp(overlap, 0.44, 0.74)
    credible *= _ramp(quality[win] - quality[lose], -0.12, -0.018)
    credible *= _ramp(free[lose] - free[win], -0.06, -0.012)
    # A full assembly may extend beyond a competing part. Only allow
    # cross-CAD suppression if the winning geometry explains that extension.
    credible *= torch.where(same, 1.0, _ramp(quality[win], 0.57, 0.86))
    weight = credible * _ramp(margin.abs(), 0.075, 0.39)
    matrix = scores.new_zeros((len(scores), len(scores)))
    matrix[win, lose] = weight
    # Do not let a defeated interpretation suppress the others in a chain.
    defeat = matrix.amax(0)
    matrix *= 1.0 - defeat[:, None]
    same_label = labels[:, None] == labels[None]
    relative = scores[:, None] / scores[None].clamp_min(1.0e-6)
    # Reward a compatible lower-ranked pose by transferring part of the
    # higher score, keeping the total number of detections unchanged.
    challenge = matrix * same_label * _ramp(relative, 0.022, 0.13)
    gap = (scores[None] - scores[:, None]).clamp_min(0.0)
    gain = challenge * gap
    winner = gain.argmax(0)
    col = torch.arange(len(scores), device=scores.device)
    chosen = torch.zeros_like(gain)
    chosen[winner, col] = gain[winner, col]
    benefit = chosen.amax(1)
    cost = chosen.amax(0)
    updated = (scores + 0.86 * benefit - 0.59 * cost).clamp(0, 1)
    # Independent labels retain their own scale. Strong, physically
    # inconsistent overlapping CADs can only be demoted, never relabelled.
    cross = matrix * (~same_label) * _ramp(relative, 0.20, 0.85)
    loss = cross.amax(0)
    return updated * (1.0 - 0.66 * loss), benefit, loss


@torch.inference_mode()
def apply(frame, db, poses):
    """Return a score-only copy, preserving all geometry, order and labels."""
    out = [dict(g) for g in poses]
    stats = dict(
        total=len(poses),
        checked=0,
        pairs=0,
        evidence=0,
        changed=0,
        champions=0,
        cross=0,
    )
    if len(poses) < 2 or frame[1] is None:
        return out, stats
    if len({(g["scene_id"], g["im_id"]) for g in poses}) != 1:
        raise ValueError("Mixed camera observations")
    if not all(math.isfinite(g["score"]) and 0 <= g["score"] <= 1 for g in poses):
        raise ValueError("Invalid confidence")
    ids = sorted(
        (i for i, g in enumerate(poses) if g["score"] >= 0.002),
        key=lambda i: (
            -poses[i]["score"],
            poses[i]["obj_id"],
            tuple(poses[i]["t"]),
            tuple(poses[i]["R"]),
        ),
    )[:MAX_POSES]
    if len(ids) < 2:
        return out, stats
    z, k = _sensor(frame)
    ordered, model, centers, sizes, labels, scores = _render(db, poses, ids, z, k)
    stats["checked"] = len(ordered)
    near, area, quality, free, auth = _claims(model, z)
    i, j, overlap = _pairs(near, centers, sizes, labels, scores)
    stats["pairs"] = len(i)
    if not len(i):
        return out, stats
    values = []
    for left, right in zip(i.split(BATCH), j.split(BATCH), strict=True):
        values.append(
            _contrast(
                model[left],
                model[right],
                z,
                near[left] & near[right],
                torch.minimum(area[left], area[right]),
            )
        )
    margin = torch.cat(values)
    stats["evidence"] = int((margin.abs() > 0.075).sum())
    new, benefit, loss = _decide(
        scores, labels, i, j, overlap, margin, quality, free, auth
    )
    stats["cross"] = int((loss > 0).sum())
    stats["champions"] = int((benefit > 0).sum())
    for idx, newscore in zip(ordered, new.tolist(), strict=True):
        if not math.isfinite(newscore) or newscore < 0 or newscore > 1:
            raise ValueError("Invalid adjustment")
        if abs(newscore - out[idx]["score"]) > 1.0e-7:
            out[idx]["score"] = newscore
            stats["changed"] += 1
    return out, stats
