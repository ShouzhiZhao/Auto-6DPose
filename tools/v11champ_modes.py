"""Revisit individual network modes before one-to-one fusion with RGB-D detections.

Input translations are in metres for the packet and in millimetres everywhere
else. Each mask contributes its network choice, nearby alternatives and wider
orientations. Corroboration is capped per segmentation source. All comparisons
are restricted to one calibrated frame, one CAD and one spatial neighbourhood.
"""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import torch
from pose6d import v11f_render as render
from . import v11roll3_fuse as fusion

SIDE = 128
# Greedy proposal spacing in fractions of diameter. Rotation is measured
# through its RMS displacement on a sphere of radius 0.35 D.
RADII = (0.014, 0.027, 0.043, 0.075, 0.125)
BATCH = 16


def _distance(r, t, b, u, S, d):
    """Minimum squared displacement over the declared object symmetries.

    r and b have shape (batch, alternatives, 3, 3). S is a single CAD's
    symmetry table and includes translations in mm for off-centre symmetries.
    """
    transformed = b[:, :, None] @ S[None, None, :, :3, :3]
    shifted = u[:, :, None, :] + (b[:, :, None] @ S[None, None, :, :3, 3:])[..., 0]
    # Centre before the dot product to avoid subtracting camera-scale numbers.
    origin = u[:, :1]
    weight = 0.35 / (3**0.5)
    a = torch.cat((r.flatten(-2) * weight, (t - origin) / d), -1)
    z = torch.cat(
        (transformed.flatten(-2) * weight, (shifted - origin[:, :, None]) / d), -1
    ).flatten(1, 2)
    delta = (
        a.square().sum(-1)[:, :, None] + z.square().sum(-1)[:, None] - 2 * (a @ z.mT)
    )
    return delta.view(len(r), r.shape[1], b.shape[1], len(S)).amin(-1).clamp_min(0)


def _shortlist(r, t, q, hit, logit, valid, sel, S, c, d):
    """Retain the original mode and seek progressively separated hypotheses."""
    m = torch.arange(len(r), device=r.device)
    safe = (
        valid
        & q.isfinite()
        & hit.isfinite()
        & logit.isfinite()
        & r.isfinite().all((-1, -2))
    )
    safe &= t.isfinite().all(-1) & (t[..., 2] > 0)
    valid = safe
    r = torch.where(
        valid[..., None, None], r, torch.eye(3, device=r.device, dtype=r.dtype)
    )
    t = torch.where(valid[..., None], t, 0.0)
    q = torch.where(valid, q, 0.0).clamp(0, 1)
    hit = torch.where(valid, hit, 0.0).clamp(0, 1)
    logits = logit.masked_fill(~valid, -torch.inf)
    rel = (
        ((logits - logits.amax(1, keepdim=True)) * 0.5).clamp(-12, 0).exp().nan_to_num()
    )
    # The ranker was trained within one proposal set. Only use local logit
    # differences, preserving the absolute hit and match probabilities.
    strength = (0.78 * q + 0.22 * hit) * (0.84 + 0.16 * rel)
    pos = r @ c + t
    drift = (pos - pos[m, sel][:, None]).norm(dim=-1) / d
    active = valid & (q >= 0.045) & (q >= 0.30 * q[m, sel, None]) & (drift < 0.25)
    utility = strength / (1 + (drift / 0.19).square())
    ids = [sel]
    live = [valid[m, sel]]
    nearest = q.new_full(q.shape, torch.inf)
    for radius in RADII:
        j = ids[-1]
        dist = _distance(r, t, r[m, j][:, None], t[m, j][:, None], S, d).squeeze(2)
        nearest = torch.minimum(nearest, dist)
        allowed = active & (nearest >= radius**2)
        top = utility.masked_fill(~allowed, -torch.inf).argmax(1)
        exists = allowed.any(1)
        ids.append(torch.where(exists, top, sel))
        live.append(exists)
    col = torch.stack(ids, 1)
    loc = m[:, None], col
    return r[loc], t[loc], strength[loc], torch.stack(live, 1)


def _crops(z, gray, K, centres, diameter):
    """Sample calibrated depth on an integer pixel lattice, no bilinear blending."""
    reach = K[:2, :2].abs().sum(1).amax() * diameter
    span = reach / (centres[:, 2] - 0.5 * diameter).clamp_min(1.0)
    step = (span / (SIDE - 18)).ceil().clamp(1, 64).long()
    uv = centres @ K.T
    xy = (uv[:, :2] / uv[:, 2:].clamp_min(1.0)).round().long()
    origin = xy - step[:, None] * (SIDE // 2)
    uv = origin[..., None] + step[:, None, None] * torch.arange(SIDE, device=z.device)
    x, y = uv[:, 0, None, :], uv[:, 1, :, None]
    h, w = z.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    pixel = (x + w * y).clamp(0, h * w - 1)
    mat = K.expand(len(centres), 3, 3).clone()
    mat[:, :2, 2] -= origin
    mat[:, :2] /= step[:, None, None]
    return (
        mat,
        z.flatten()[pixel] * inside,
        gray.flatten()[pixel] * inside,
        inside,
        (y + x * h).clamp(0, h * w - 1).int(),
        step,
    )


def _masks(rows, shape, dev):
    """Store run endpoints for querying only pixels occupied by each crop."""
    counts = [row["seg"]["counts"] for row in rows]
    h, w = shape
    table = np.full((len(rows), max(map(len, counts))), h * w, dtype=np.int32)
    areas = []
    for j, v in enumerate(counts):
        if (
            tuple(rows[j]["seg"]["size"]) != (h, w)
            or not v
            or min(v) < 0
            or sum(v) != h * w
        ):
            raise ValueError("Incorrect mask geometry")
        table[j, : len(v)] = np.cumsum(v)
        areas.append(sum(v[1::2]))
    return torch.as_tensor(table, device=dev), torch.tensor(
        areas, device=dev, dtype=torch.float32
    )


def _measure(model, z, gray, visible, mask, area):
    """Score visible rays and explain the measured part of the proposed mask.

    A closer foreground object is not a free-space violation. Unsupported
    far-away patches cannot get strong evidence from a tiny visible sliver.
    """

    def total(v):
        return v.sum((-2, -1))

    sigma = (1.35 + 2.0e-6 * z.square()).clamp(1.6, 8.0)
    delta = (z - model) / sigma
    surface = (model > 0) & visible
    valid = surface & (z > 0)
    test = valid & (delta >= -3.0)
    observed = mask & (z > 0)
    near = test * (3.0 - delta.abs()).clamp(0, 1)
    agreement = test / (1 + (delta / 1.6).square())
    free = test * ((delta - 2.0) / 2.5).clamp(0, 1)
    support = total(test)
    n = support.clamp_min(1)
    fit = total(agreement) / n
    conflict = total(free) / n
    matched = total(near * mask)
    # Account for mask pixels outside the candidate footprint.
    den = torch.maximum(total(observed).float(), 0.60 * area).clamp_min(1)
    recall = (matched / den).clamp(0, 1)
    precision = matched / n
    extent = total(surface).clamp_min(1)
    coverage = total(near) / extent
    # An occlusion boundary belongs to the nearer surface. Compare the
    # directed outer contour only where the surface itself is supported.
    rim = torch.zeros_like(model)
    aligned = torch.zeros_like(model)
    for axis in (-1, -2):
        for dp in (-1, 1):
            nxt = model.roll(dp, axis)
            boundary = ((nxt == 0) | (nxt > model + 3 * sigma)) * near
            far = z.roll(dp, axis)
            jump = ((far - z - 1.5 * sigma) / (2 * sigma)).clamp(0, 1)
            contrast = ((gray.roll(dp, axis) - gray).abs() / 0.18).clamp(0, 1)
            edge = torch.maximum(jump, 0.7 * contrast) * (
                (far <= 0) | (far >= z - 1.5 * sigma)
            )
            aligned += boundary * edge
            rim += boundary
    edge = total(aligned) / (total(rim) + 5.0)
    trust = (matched / 45).clamp(0, 1) * (coverage / 0.16).clamp(0, 1)
    quality = (
        0.42 * fit + 0.24 * recall + 0.19 * precision + 0.15 * edge - 0.30 * conflict
    )
    return quality.clamp(0, 1) * trust, matched, coverage, conflict


def _verify(frame, cad, rows, r, t, owner):
    points, faces, c = cad[:3]
    d = cad[-1]
    rgb, depth, K = frame
    z = depth[0, 0].float()
    z = torch.where(z.isfinite() & (z > 0) & (z < 65535), z, 0.0)
    gray = rgb[0].float().mean(0)
    table, areas = _masks(rows, z.shape, z.device)
    values = []
    batch = max(1, min(BATCH, 3_000_000 // len(points)))
    for first in range(0, len(r), batch):
        s = slice(first, first + batch)
        ids = owner[s]
        mat, sensor, intensity, inside, index, step = _crops(
            z, gray, K.float(), t[s] + r[s] @ c, d
        )
        bounds = table.index_select(0, ids)
        bins = torch.searchsorted(
            bounds, index.flatten(1).contiguous(), right=True, out_int32=True
        )
        mask = (bins.reshape_as(sensor) % 2 == 1) & inside
        model = render.raster(render.project(points, r[s], t[s], mat), faces, SIDE)[0]
        area = areas[ids] / step.float().square()
        # Ignore crop borders for directed contour measurements.
        inside[:, 0] = inside[:, -1] = False
        inside[:, :, 0] = inside[:, :, -1] = False
        metrics = _measure(model, sensor, intensity, inside, mask, area)
        values.append(torch.stack(metrics, 1))
    return torch.cat(values).unbind(1)


def _overlap(rows, dev):
    from pycocotools import mask as coco

    h, w = rows[0]["seg"]["size"]
    masks = coco.frPyObjects([g["seg"] for g in rows], h, w)
    result = coco.iou(masks, masks, [0] * len(rows))
    return torch.as_tensor(result, device=dev, dtype=torch.float32)


def _pool(cad, S, rows, r, t, q, owner, slot, evidence):
    """At most one vote per source and no cross-instance averaging."""
    c, d = cad[2], cad[-1]
    fit, matched, coverage, conflict = evidence
    prior = q.new_tensor([v["unified_prior"] for v in rows])[owner].clamp(0, 1)
    overlap = _overlap(rows, q.device)
    overlap = overlap[owner[:, None], owner[None, :]]
    pos = t + r @ c
    delta = pos[:, None] - pos[None]
    gap = delta.norm(dim=-1) / d
    support = torch.zeros_like(q)
    # Chunk the larger, symmetry-expanded dimension to bound memory.
    chunk = max(1, 2_000_000 // (len(q) * len(S)))
    D = torch.cat(
        [
            _distance(
                r[None], t[None], r[None, s : s + chunk], t[None, s : s + chunk], S, d
            )[0]
            for s in range(0, len(q), chunk)
        ],
        1,
    )
    D = (0.5 * (D + D.mT)).clamp_min(0)
    same_site = (gap < 0.13) & (overlap > 0.32)
    witness = (1 + D / 0.038**2).reciprocal() * same_site * overlap.sqrt()
    witness *= q[None] * (0.30 + 0.70 * fit[None])
    names = sorted({g["src"] for g in rows})
    source = torch.tensor([names.index(g["src"]) for g in rows], device=q.device)[owner]
    for i in range(len(names)):
        vote = witness.masked_fill(source[None] != i, 0).amax(1)
        support += vote * (source != i)
    support = 1 - torch.exp(-support)
    # Evaluate one competing mode independently of rank. The network's
    # original mode remains competitive when observed geometry is inconclusive.
    merit = q * (0.34 + 0.66 * fit) * (0.76 + 0.24 * support)
    merit *= torch.where(slot == 0, 1.0, 0.96)
    good = (matched >= 20) & (coverage >= 0.045) & (conflict < 0.46) & (fit > 0.16)
    score = merit * (0.18 + 0.82 * prior.sqrt()) * (0.72 + 0.28 * support)
    score = score.masked_fill(~good, 0.0)
    # Consolidate only near-duplicate modes. A distinct orientation may
    # remain at lower confidence without averaging two incompatible poses.
    unique = (D < 0.034**2) | ((D < 0.062**2) & same_site)
    rival = (same_site & (gap < 0.10)) | (owner[:, None] == owner[None, :])
    ordered = score.argsort(descending=True, stable=True)
    # Limit masking decisions to high-merit rows. Reduction is small and
    # independent of pose count on a crowded scene.
    active = score > 0.015
    # Keep the priority order deterministic and avoid sequential GPU launches.
    ids = ordered[active[ordered]]
    if not len(ids):
        return ids, score[ids]
    count = len(ids)
    sel = ids[:, None], ids[None, :]
    conflicts = unique[sel].cpu().numpy()
    nearby = rival[sel].cpu().numpy()
    occupied = np.zeros(count, dtype=bool)
    neighbours = np.zeros(count, dtype=np.int32)
    weights = np.zeros(count, dtype=np.float32)
    for i in range(count):
        if occupied[i] or neighbours[i] >= 2:
            continue
        weights[i] = 1.0 if not neighbours[i] else 0.45
        occupied |= conflicts[i]
        neighbours += nearby[i]
    scale = torch.as_tensor(weights, device=q.device)
    return ids[scale > 0], score[ids[scale > 0]] * scale[scale > 0]


@torch.inference_mode()
def apply(db, key, rows, pred, dev, base):
    """Return all base detections enriched with geometry-verified alternative modes."""
    dev = torch.device(dev)
    if not np.array_equal(pred["idx"], [row["id"] for row in rows]):
        raise ValueError("Row / network packet mismatch")
    if any((g["scene"], g["image"]) != tuple(key) for g in rows) or any(
        (g["scene_id"], g["im_id"]) != tuple(key) for g in base
    ):
        raise ValueError("Mixed observations")
    groups = defaultdict(list)
    for j, v in enumerate(pred["selected_mode"]):
        if v >= 0:
            if not pred["mode_valid"][j, v]:
                raise ValueError("Invalid selected mode")
            groups[rows[j]["oid"]].append(j)
    frame = db.frame(*key)
    stats = dict(requests=len(rows), checked=0, retained=0, alternative=0)
    extra = []
    for oid, ix in groups.items():
        cad, S, _ = db.cad(oid)

        def column(name):
            return torch.as_tensor(pred[name][ix], device=dev)

        r, t, q, hit, rank = [
            column(k).float()
            for k in ("mode_R", "mode_t", "mode_probs", "p_hit", "ranking_logit")
        ]
        valid = column("mode_valid")
        sel = column("selected_mode").long()
        r, t, q, alive = _shortlist(
            r, 1000 * t, q, hit, rank, valid, sel, S.float(), cad[2], cad[-1]
        )
        owner, slot = torch.where(alive)
        if not len(owner):
            continue
        r, t, q = [v[owner, slot] for v in (r, t, q)]
        subset = [rows[j] for j in ix]
        metrics = _verify(frame, cad, subset, r, t, owner)
        ids, scores = _pool(cad, S.float(), subset, r, t, q, owner, slot, metrics)
        stats["checked"] += len(owner)
        stats["retained"] += len(ids)
        vals = torch.cat(
            (slot[ids, None], scores[:, None], r[ids].flatten(1), t[ids]), 1
        ).tolist()
        for col in vals:
            extra.append(
                dict(
                    scene_id=int(key[0]),
                    im_id=int(key[1]),
                    obj_id=int(oid),
                    score=col[1],
                    R=col[2:11],
                    t=col[11:14],
                )
            )
            stats["alternative"] += int(col[0] > 0)
    output, merge = fusion.fuse(base, extra, db)
    stats.update(merge)
    return output, stats
