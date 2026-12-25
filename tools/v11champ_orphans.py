"""Discover unclaimed surfaces near repeated, verified CAD instances in one frame.

Camera and CAD positions are in mm. No detector label is required on a new site.
The only appearance exemplars are depth-supported projections of this same CAD
in the given image. Emit a bounded list of visible-mask prompts, never boxes.
"""

from __future__ import annotations
from collections import defaultdict
import cv2
import numpy as np
import torch
from pycocotools import mask as coco
from pose6d import v11f_render as render

LIMIT = 10
SIDE = 960
MAX_POSES = 48
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
KERNEL = np.ones((3, 3), np.uint8)


def _sensor(frame):
    rgb, Z, K = frame
    h, w = Z.shape[-2:]
    if Z.shape != (1, 1, h, w) or rgb.shape != (1, 3, h, w) or K.shape != (3, 3):
        raise ValueError("Expected one registered RGB-D frame")
    scale = min(1.0, SIDE / max(h, w))
    H, W = round(h * scale), round(w * scale)
    depth = Z[0, 0].float().cpu().numpy()
    color = rgb[0].permute(1, 2, 0).float().cpu().numpy()
    if (H, W) != (h, w):
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST_EXACT)
        color = cv2.resize(color, (W, H), interpolation=cv2.INTER_AREA)
    z = np.where((depth > 0) & (depth < 65535), depth, 0.0).astype(np.float32)
    k = K.float().clone()
    factors = k.new_tensor([W / w, H / h])
    k[:2] *= factors[:, None]
    k[:2, 2] += 0.5 * (factors - 1)
    return cv2.GaussianBlur(np.nan_to_num(color).clip(0, 1), (3, 3), 0.8), z, k


def _leaders(poses, db):
    """Distinct positions first. A second rotation is not a second example."""
    groups = defaultdict(list)
    for p in poses:
        if p["score"] >= 0.12:
            groups[int(p["obj_id"])].append(p)
    if not any(len(g) >= 2 for g in groups.values()):
        return []
    out = []
    for oid, group in groups.items():
        ordered = sorted(
            group, key=lambda p: (-p["score"], tuple(p["t"]), tuple(p["R"]))
        )
        peak = ordered[0]["score"]
        if peak < 0.26:
            continue
        cad = db.cad(oid)[0]
        c = cad[2].detach().cpu().numpy()
        d = float(cad[-1])
        centers = []
        for p in ordered:
            if p["score"] < 0.19 * peak:
                break
            x = np.asarray(p["R"]).reshape(3, 3) @ c + np.asarray(p["t"])
            if x[2] <= 0 or not np.isfinite(x).all():
                continue
            if (
                centers
                and np.square(np.asarray(centers) - x).sum(1).min() < (0.24 * d) ** 2
            ):
                continue
            centers.append(x)
            out.append((float(p["score"]), oid, x, p))
    return sorted(out, key=lambda t: (-t[0], t[1], tuple(t[2])))[:MAX_POSES]


def _supported(db, leaders, z, k):
    """Reject free-space conflicts, then remove *only* depth-agreeing pixels."""
    groups = defaultdict(list)
    for item in leaders:
        groups[item[1]].append(item)
    if not any(len(g) > 1 for g in groups.values()):
        return {}, None
    h, w = z.shape
    depth = torch.as_tensor(z, device=k.device)
    sigma = (1.4 + 1.9e-6 * depth.square()).clamp(1.7, 7.0)
    explained = torch.zeros_like(depth, dtype=torch.bool)
    references = {}
    for oid, group in groups.items():
        p, f, c, *_ = db.cad(oid)[0]
        step = max(1, min(10, 2_000_000 // len(p)))
        seen = []
        reference = torch.zeros_like(explained)
        for begin in range(0, len(group), step):
            items = group[begin : begin + step]
            R = k.new_tensor([v[3]["R"] for v in items]).reshape(-1, 3, 3)
            t = k.new_tensor([v[3]["t"] for v in items])
            model = render.raster(render.project(p, R, t, k[None]), f, max(h, w))[0][
                :, :h, :w
            ]
            diff = (depth - model) / sigma
            fg = model > 0
            visible = fg & (depth > 0) & (diff >= -3)
            aligned = visible & (diff.abs() < 2.75)
            count = aligned.sum((1, 2))
            area = fg.sum((1, 2))
            support = visible.sum((1, 2))
            valid = (count >= 48) & (count > 0.115 * area) & (count > 0.52 * support)
            trusted = aligned & valid[:, None, None]
            explained |= trusted.any(0)
            reference |= trusted.any(0)
            for item, (ok, size) in zip(items, torch.stack((valid, area), 1).tolist()):
                if ok:
                    seen.append((item[2], size, item[0]))
        if len(seen) >= 2 and max(g[2] for g in seen) >= 0.26:
            xyz = np.stack([g[0] for g in seen])
            footprint = np.median([n * x[2] ** 2 for x, n, _ in seen])
            references[oid] = (
                xyz,
                float(footprint),
                float(db.cad(oid)[0][-1]),
                reference.cpu().numpy(),
            )
    return references, explained.cpu().numpy()


def _color_bins(rgb):
    lum = rgb.mean(2)
    c = (rgb - lum[..., None]) / (0.23 + lum[..., None])
    # Histogram over brightness and two independent chromaticity coordinates.
    a = np.minimum((lum * 20).astype(np.int32), 19)
    b = np.clip(np.rint(c[..., 0] * 10 + 9), 0, 18).astype(np.int32)
    d = np.clip(np.rint(c[..., 2] * 10 + 9), 0, 18).astype(np.int32)
    return (a * 19 + b) * 19 + d


def _histogram(bins):
    a = np.bincount(bins, minlength=20 * 19 * 19).astype("f").reshape(20, 19, 19)
    # Apply a separable 3D kernel without mixing distant hue bins.
    q = cv2.GaussianBlur(
        a.transpose(1, 2, 0).copy(), (3, 3), 0.75, borderType=cv2.BORDER_REPLICATE
    )
    q = cv2.GaussianBlur(
        q.transpose(2, 0, 1).reshape(20, -1),
        (1, 5),
        1.25,
        borderType=cv2.BORDER_REPLICATE,
    )
    return q.ravel() / max(float(q.sum()), 1.0e-8)


def _appearance(bins, ref, background):
    sample = cv2.erode(ref.astype("u1"), CROSS) > 0
    fg = _histogram(bins[sample if sample.sum() > 60 else ref])
    # Keep dark and bright variants of common colours. Weakly distinctive
    # colours remain usable when their geometric support is strong.
    density = fg / (fg + 0.11 * background + 0.00004)
    density *= np.minimum(1, np.sqrt(fg / 0.00065))
    return density[bins]


def _edges(rgb, z):
    valid = z > 0
    high = cv2.dilate(z, CROSS)
    low = cv2.erode(np.where(valid, z, 1.0e6).astype("f"), CROSS)
    sigma = np.clip(1.4 + 1.9e-6 * z * z, 1.7, 7.0)
    jump = (high - low) > 5.5 * sigma
    # A change of surface slope can separate parts even without a large step.
    smoothed = cv2.medianBlur(z, 3)
    bend = np.abs(cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3)) / 4
    chroma = np.max(cv2.dilate(rgb, CROSS) - cv2.erode(rgb, CROSS), axis=2)
    seam = (chroma > 0.125) | (bend > 2.7 * sigma)
    return jump, seam, sigma


def _components(core, grow, limit=80):
    """Erode unreliable joins and regrow within the original measured support."""
    labels, ids, stats, _ = cv2.connectedComponentsWithStats(
        core.astype("u1"), connectivity=4
    )
    h, w = grow.shape
    indices = np.flatnonzero(
        (stats[:, 4] >= 12) & (stats[:, 4] < 0.28 * h * w) & (np.arange(labels) > 0)
    )
    indices = indices[np.argsort(-stats[indices, 4], kind="stable")[:limit]]
    for j in indices:
        x, y, b, a, _ = stats[j]
        if min(a, b) < 3:
            continue
        yy = slice(max(0, y - 3), min(h, y + a + 3))
        xx = slice(max(0, x - 3), min(w, x + b + 3))
        m = (ids[yy, xx] == j).astype("u1")
        expanded = cv2.dilate(m, KERNEL, iterations=2).astype(bool)
        mask = expanded & grow[yy, xx]
        if mask.sum() >= 20:
            yield yy, xx, mask


def _encode(mask):
    a = mask.ravel(order="F").astype(np.int8)
    runs = np.flatnonzero(a[1:] != a[:-1]) + 1
    counts = np.diff(np.r_[0, runs, a.size]).tolist()
    if a[0]:
        counts.insert(0, 0)
    return dict(counts=counts, size=list(mask.shape))


def _resize(mask, shape):
    if mask.shape == shape:
        return mask
    return cv2.resize(
        mask.astype("u1"), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST_EXACT
    ).astype(bool)


def _raw_parts(raw, rles, available, jump, seam, shape):
    """Split a merged proposal or reuse a wrong-class segment as a location."""
    if not raw:
        return
    m = _resize(available, shape)
    region = coco.encode(np.asfortranarray(m, dtype=np.uint8))
    frac = coco.iou(rles, [region], [1])[:, 0]
    # One regional vote per site, regardless of its original classification.
    weak = np.asarray([min(1.0, max(0.0, float(g["score"]))) for g in raw])
    active = np.flatnonzero(frac > 0.11)
    if not len(active):
        return
    order = active[
        np.argsort(-(frac[active] * (0.7 + 0.3 * weak[active])), kind="stable")
    ]
    opts = order[:100]
    items = [rles[i] for i in opts]
    cover = coco.iou(items, items, [0] * len(items))
    solved = np.zeros(len(opts), bool)
    n = 0
    for j, i in enumerate(opts):
        if solved[j]:
            continue
        solved |= cover[j] > 0.80
        piece = _resize(coco.decode(rles[i]).astype(bool), available.shape) & available
        if piece.sum() < 25:
            continue
        n += 1
        x, y, w, h = cv2.boundingRect(piece.astype("u1"))
        yy, xx = slice(y, y + h), slice(x, x + w)
        if min(w, h) < 3:
            continue
        yield yy, xx, piece[yy, xx]
        # Disconnected parts are separate hypotheses. Do not join them by box.
        core = piece[yy, xx] & ~(jump[yy, xx] | seam[yy, xx])
        for v, u, mask in _components(core, piece[yy, xx], 4):
            yield slice(y + v.start, y + v.stop), slice(x + u.start, x + u.stop), mask
        if n >= 20:
            break


def _quality(part, z, affinity, sigma, kref, focus):
    yy, xx, mask = part
    u0, v0 = xx.start, yy.start
    ys, xs = np.where(mask)
    if len(xs) < 24:
        return None
    u = xs + u0
    v = ys + v0
    ctr, area_mm, d = focus
    zvals = z[v, u]
    near, depth, far = np.percentile(zvals, [5, 50, 95])
    if depth <= 0 or far - near > 0.84 * d:
        return None
    fraction = len(u) * depth**2 / area_mm
    if fraction < 0.037 or fraction > 1.50:
        return None
    f, k_inv = kref
    width = (np.ptp(u) + 1) * depth / f / d
    height = (np.ptp(v) + 1) * depth / f / d
    if max(width, height) > 1.27 or max(width, height) < 0.115:
        return None
    fill = len(u) / ((np.ptp(u) + 1) * (np.ptp(v) + 1))
    if fill < 0.10:
        return None
    xy = (k_inv @ np.array([np.mean(u), np.mean(v), 1.0])) * depth
    gap = np.linalg.norm(ctr - xy, axis=1).min() / d
    if gap > 4.0:
        return None
    # Occlusion is a strong explanation for a very small surface fragment.
    h, w = z.shape
    Sy = slice(max(0, yy.start - 3), min(h, yy.stop + 3))
    Sx = slice(max(0, xx.start - 3), min(w, xx.stop + 3))
    tile = z[Sy, Sx]
    local = np.zeros(tile.shape, "u1")
    local[v - Sy.start, u - Sx.start] = 1
    border = (cv2.dilate(local, KERNEL, iterations=3) > 0) & (local == 0) & (tile > 0)
    closest = cv2.dilate(tile * local, KERNEL, iterations=3)
    occ = float(((tile < closest - 3.5 * sigma[Sy, Sx]) & border).sum()) / (
        border.sum() + 1
    )
    affinity_score = float(affinity[v, u].mean())
    if affinity_score < 0.32:
        return None
    size = min(1.0, fraction / 0.16) * min(1.0, 0.85 / fraction)
    neighbour = 1 / (1 + (gap / 2.8) ** 2)
    quality = (
        (0.22 + 0.78 * affinity_score) * (0.4 + 0.6 * size) * (0.64 + 0.36 * neighbour)
    )
    quality *= 0.68 + 0.32 * min(1.0, occ / 0.28 + fraction / 0.75)
    return float(quality), part


def _prune(proposals, previous, raw, raw_rles, shape, reduced, scene, image):
    if not proposals:
        return []
    ids = []
    bitmaps = []
    scores = []
    # Keep the number of full-resolution RLE encodes bounded independently
    # of the amount of texture and contour fragmentation.
    for oid, candidates in proposals.items():
        for score, (yy, xx, bit) in sorted(candidates, key=lambda x: -x[0])[:36]:
            mask = np.zeros(reduced, dtype=bool)
            mask[yy, xx] = bit
            ids.append(oid)
            bitmaps.append(mask)
            scores.append(score)
    if not ids:
        return []
    rles = [
        coco.encode(np.asfortranarray(_resize(mask, shape), dtype="u1"))
        for mask in bitmaps
    ]
    oid = np.array(ids)
    score = np.asarray(scores)
    if previous:
        used = coco.frPyObjects([m["seg"] for m in previous], *shape)
        cov = coco.iou(rles, used, [0] * len(used))
        same = oid[:, None] == np.asarray([r["oid"] for r in previous])[None]
        covered = np.where(same, cov, 0.0).max(1)
        score *= np.where(covered >= 0.61, 0, 1.0 - 0.50 * covered)
    if raw:
        mat = coco.iou(rles, raw_rles, [0] * len(raw_rles))
        owner = oid[:, None] == np.asarray([r["oid"] for r in raw])[None]
        agreement = np.where(owner, mat, 0.0).max(1)
        # Cross-label support only confirms that the region is object-like.
        score *= 0.76 + 0.12 * mat.max(1) + 0.12 * agreement
    iou = coco.iou(rles, rles, [0] * len(rles))
    sizes = np.array([v.sum() for v in bitmaps])
    ratio = iou * (sizes[:, None] + sizes[None, :]) / (1 + iou)
    containment = ratio / np.minimum(sizes[:, None], sizes[None, :]).clip(1)
    result = []
    valid = score >= 0.19
    for j in np.argsort(-score, kind="stable"):
        if not valid[j]:
            continue
        result.append(
            dict(
                scene=int(scene),
                image=int(image),
                oid=int(oid[j]),
                seg=_encode(_resize(bitmaps[j], shape)),
                score=float(np.clip(0.8 * score[j], 0, 1)),
                src="residual",
            )
        )
        valid &= ~((iou[j] > 0.34) | (containment[j] > 0.75))
        if len(result) >= LIMIT:
            break
    return result


@torch.inference_mode()
def propose(frame, db, poses, raw, previous):
    """Return at most ten new same-frame visible masks, without using pose labels."""
    if not poses or frame[1] is None:
        return []
    scene, image = poses[0]["scene_id"], poses[0]["im_id"]
    if any((p["scene_id"], p["im_id"]) != (scene, image) for p in poses) or any(
        (p["scene"], p["image"]) != (scene, image)
        for rows in (raw, previous)
        for p in rows
    ):
        raise ValueError("One frame required")
    leaders = _leaders(poses, db)
    if len(leaders) < 2:
        return []
    rgb, z, K = _sensor(frame)
    refs, explained = _supported(db, leaders, z, K)
    if not refs:
        return []
    shape = tuple(frame[1].shape[-2:])
    if any(tuple(g["seg"]["size"]) != shape for coll in (raw, previous) for g in coll):
        raise ValueError("Mixed image sizes")
    rles = coco.frPyObjects([g["seg"] for g in raw], *shape) if raw else []
    trust = (z > 0) & ~explained
    if not trust.any():
        return []
    jump, seam, sigma = _edges(rgb, z)
    bins = _color_bins(rgb)
    background = _histogram(bins[z > 0])
    k = K.cpu().numpy()
    kref = (float(max(k[0, 0], k[1, 1])), np.linalg.inv(k))
    proposals = defaultdict(list)
    for oid, (xyz, area, d, ref) in refs.items():
        affinity = _appearance(bins, ref, background)
        proximity = (z > xyz[:, 2].min() - 2.5 * d) & (z < xyz[:, 2].max() + 2.5 * d)
        viable = trust & proximity
        grow = viable & (affinity > 0.19)
        masks = list(_components(viable & (affinity > 0.38) & ~jump & ~seam, grow))
        masks.extend(_components(viable & (affinity > 0.59) & ~jump, grow))
        masks.extend(
            _raw_parts(raw, rles, viable & (affinity > 0.10), jump, seam, shape)
        )
        for piece in masks:
            candidate = _quality(piece, z, affinity, sigma, kref, (xyz, area, d))
            if candidate is not None:
                proposals[oid].append(candidate)
    return _prune(proposals, previous, raw, rles, shape, z.shape, scene, image)
