"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from pose6d import v11f_render as raster
from .v11_state import require
from . import v11v_tless as evidence, v11v_tless_pair as competition
from .v11v_exclusion import rerank

SOURCES = ("spot", "sam6d", "cnos")


SAMPLES = 512


MAX_RES = 720


def bitmap(rle, dev):
    counts = np.asarray(rle["counts"], dtype=np.int64)
    shape = tuple(rle["size"])
    require(
        len(shape) == 2
        and counts.ndim == 1
        and counts.min() >= 0
        and counts.sum() == shape[0] * shape[1],
        "Invalid input RLE",
    )
    flat = np.repeat((np.arange(len(counts)) % 2).astype(np.uint8), counts)
    return torch.as_tensor(flat.reshape(shape, order="F").copy(), device=dev).bool()


def cloud(mask, z, K):
    # Fixed draw independent of request order, image identifier and class.
    v, u = torch.where(mask & (z > 0))
    if len(u) > SAMPLES:
        ix = torch.as_tensor(
            np.random.default_rng(90317).choice(len(u), SAMPLES, replace=False),
            device=z.device,
        )
        u, v = u[ix], v[ix]
    rays = torch.stack((u, v, torch.ones_like(u)), 1).double()
    return (rays @ torch.linalg.inv(K.double()).T) * z[v, u, None]


def symmetric_distances(R, t, S, d):
    """Map each candidate to the nearest equivalent pose of each reference."""
    variants = R[:, None] @ S[None, :, :3, :3]
    shifted = t[:, None] + (R[:, None] @ S[None, :, :3, 3:])[..., 0]
    linear = (t[:, None, None] - shifted[None]).square().sum(-1) / d**2
    angular = (R[:, None, None] - variants[None]).square().sum((-1, -2))
    sq, idx = (linear + angular * (0.35**2 / 3)).min(-1)
    j = torch.arange(len(R), device=R.device)[None]
    return sq.sqrt(), variants[j, idx], shifted[j, idx]


def average(R, t, S, d, reliability, iou, gap):
    dist, r, a = symmetric_distances(R, t, S, d)
    # Neighbour agreement applies only to compatible 3-D locations. Never
    # interpolate across distant modes, even for an almost identical mask.
    close = (dist < 0.063) & (gap < 0.065) & (iou > 0.50)
    kernel = (1 + (dist / 0.035).square()).reciprocal().square()
    weights = kernel * close * reliability[None]
    weights.diagonal().add_(reliability + 0.00001)
    weights = weights / weights.sum(1, keepdim=True)
    total = (weights[..., None, None] * r).sum(1)
    U, _, Vh = torch.linalg.svd(total)
    flip = torch.linalg.det(U @ Vh).sign()
    corr = torch.ones_like(t)
    corr[:, 2] = flip
    mean = (U * corr[:, None, :]) @ Vh
    shift = (weights[..., None] * a).sum(1)
    blend = close.sum(1) > 1
    return (
        torch.where(blend[:, None, None], mean, R),
        torch.where(blend[:, None], shift, t),
        dist,
    )


def fuse(cad, S, records):
    _, _, c, _, _, _, d = cad

    def stack(k):
        return torch.stack([r[k] for r in records])

    R, t = stack("R").float(), stack("t").float()
    q = stack("q").float().clamp(0, 1)
    energy = stack("depth").float().clamp(0, 1)
    prior = R.new_tensor([r["prior"] for r in records]).clamp(0, 1)
    source = torch.tensor([SOURCES.index(r["src"]) for r in records], device=R.device)
    mask = stack("mask").flatten(1).float()
    inter = mask @ mask.T
    area = mask.sum(1)
    iou = inter / (area[:, None] + area[None] - inter).clamp_min(1)
    pos = t + R @ c
    gap = (pos[:, None] - pos[None]).norm(dim=2) / d
    base = q * prior * (0.60 + 0.40 * energy)
    r, a, dist = average(R, t, S, d, base, iou, gap)
    sim = (1 + (dist / 0.075).square()).reciprocal()
    near = (gap < 0.18) & ((iou > 0.12) | (gap < 0.06))
    votes = torch.stack(
        [
            (sim * near).masked_fill(source[None] != s, 0).amax(1)
            for s in range(len(SOURCES))
        ]
    ).mean(0)
    score = base * (0.50 + 0.50 * votes)
    # Keep a distinct depth layer even if two masks have high 2-D IoU.
    conflict = ((iou > 0.5) & (gap < 0.22)) | (dist < 0.035)
    active = torch.ones_like(score, dtype=torch.bool)
    keep = torch.zeros_like(active)
    for j in score.argsort(descending=True, stable=True).tolist():
        keep[j] = active[j]
        active &= ~(conflict[j] & keep[j])
    ids = torch.where(keep)[0]
    return r[ids], a[ids], score[ids]


def full_frame(frame, items, assets):
    """Depth, contour and inter-object comparisons at uniform pixel scale."""
    rgb, Z, K = frame
    h, w = Z.shape[-2:]
    if max(h, w) > MAX_RES:
        scale = MAX_RES / max(h, w)
        size = (round(h * scale), round(w * scale))
        rgb = F.interpolate(rgb, size, mode="bilinear", align_corners=False)
        Z = F.interpolate(Z, size, mode="nearest-exact")
        K = K.clone()
        coef = K.new_tensor([size[1] / w, size[0] / h])
        K[:2] *= coef[:, None]
        K[:2, 2] += (coef - 1) * 0.5
        h, w = size
    z = Z[0, 0]
    gray = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1)
    edge = evidence._sensor_edges(Z[:, 0], gray)[0]
    model = []
    labels = []
    for oid, (r, t, _) in items:
        p, f = assets.cad(oid)[0][:2]
        for first in range(0, len(r), 8):
            projected = raster.project(
                p, r[first : first + 8], t[first : first + 8], K[None]
            )
            model.append(raster.raster(projected, f, max(h, w))[0][:, :h, :w])
        labels.extend([oid] * len(r))
    models = torch.cat(model)
    prior = torch.cat([x[2] for _, x in items]).clamp(0, 1)
    delta = evidence._evidence(
        models, z[None].expand_as(models), edge[None].expand_as(models)
    )
    prior = prior / (prior + (1 - prior) * torch.exp(-delta))
    scores = competition._adjust(
        models, z, edge, torch.tensor(labels, device=z.device), prior
    )
    start = 0
    for oid, (R, t, _) in items:
        _, _, c, _, _, _, d = assets.cad(oid)[0]
        sl = slice(start, start + len(R))
        scores[sl] = rerank(scores[sl], t + R @ c, d)
        start += len(R)
    return scores


def finalize(key, frame, groups, assets):
    items = []
    for oid in sorted(groups):
        cad, S, _ = assets.cad(oid)
        items.append((oid, fuse(cad, S, groups[oid])))
    if not items:
        return []
    scores = full_frame(frame, items, assets)
    pos = torch.cat([torch.cat((R.flatten(1), t), 1) for _, (R, t, _) in items])
    require(
        bool(
            torch.isfinite(pos).all()
            & torch.isfinite(scores).all()
            & (pos[:, -1] > 0).all()
            & (scores >= 0).all()
            & (scores <= 1).all()
        ),
        "Nonfinite or invalid prediction",
    )
    labels = [oid for oid, (R, _, _) in items for _ in range(len(R))]
    values = torch.cat([scores[:, None], pos], 1).tolist()
    return [
        dict(
            scene_id=int(key[0]),
            im_id=int(key[1]),
            obj_id=int(oid),
            score=v[0],
            R=v[1:10],
            t=v[10:13],
        )
        for oid, v in zip(labels, values, strict=True)
    ]
