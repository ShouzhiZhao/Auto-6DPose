"""Reconsider weak single-source labels using CAD silhouettes, depth and color."""

import math
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from pose6d.v11f_render import project, raster
from ..schema import Observation
from ..contours import bank_for


def directions(k, device):
    camera = []
    for i in range(k):
        z = (i + 0.5) / k * 2 - 1
        a = i * math.pi * (3 - math.sqrt(5))
        w = math.sqrt(1 - z * z)
        v = np.array([w * math.cos(a), w * math.sin(a), z])
        x = np.array([-math.sin(a), math.cos(a), 0])
        camera.append(np.stack([x, np.cross(v, x), v]))
    for a in np.eye(3):
        for sign in (1, -1):
            v = sign * a
            x = np.roll(a, 1)
            camera.append(np.stack([x, np.cross(v, x), v]))
    return torch.tensor(np.stack(camera), device=device, dtype=torch.float32)


def twist(k, device):
    return torch.tensor(
        Rotation.from_euler("z", np.arange(k)[:, None] * 2 * np.pi / k).as_matrix(),
        device=device,
        dtype=torch.float32,
    )


# Center and scale features to compare masks and observed depths under rotation.
# Descriptors are bilinear histograms of occupied pixels, height and curvature.
def descriptor(p, good, side=15):
    w = good.float()
    n = w.sum(1).clamp_min(1)
    mid = (w[..., None] * p).sum(1) / n[:, None]
    off = p - mid[:, None]
    std = ((off**2 * w[..., None]).sum(1) / n[:, None]).clamp_min(0.01).sqrt()
    scale = std[:, :2].norm(dim=-1).clamp_min(2.0)
    unit = off / scale[:, None, None]
    xy = (side - 1) * 0.5 + unit[:, :, :2] * (side * 0.23)
    base = xy.floor()
    delta = xy - base
    uv = base.long().clamp(0, side - 2)
    x, y = delta.unbind(-1)
    idx = uv[:, :, 1] * side + uv[:, :, 0]
    z = (unit[:, :, 2] * 1.7).clamp(-1.4, 1.4)
    val = torch.stack([w, w * z, w * z.abs()], 1)
    out = p.new_zeros(len(p), 3, side * side)
    for k, v in [
        (0, (1 - x) * (1 - y)),
        (1, x * (1 - y)),
        (side, (1 - x) * y),
        (side + 1, x * y),
    ]:
        out.scatter_add_(2, (idx + k)[:, None].expand_as(val), val * v[:, None])
    occ = out[:, 0:1]
    shape = (occ / (n[:, None, None] * 0.004)).clamp(0, 1).sqrt()
    dep = (out[:, 1:] / (occ + 0.0002 * n[:, None, None])) * shape
    rep = torch.cat([shape, dep[:, :1] * 0.8, dep[:, 1:] * 0.5], 1)
    return F.normalize(rep.flatten(1), dim=1), mid, scale, std


def samples(xyz, tri, center, diam, R, size=96, count=640):
    # A finite pinhole at ~8 diameters is closer to most calibrated captures than orthographic projection.
    d = 8.25 * diam
    fx = (size - 1) * 8.25 / 1.22
    K = xyz.new_tensor([[fx, 0, (size - 1) / 2], [0, fx, (size - 1) / 2], [0, 0, 1.0]])
    shift = xyz.new_tensor([0.0, 0.0, d])
    z, _ = raster(
        project(xyz - center, R, shift.expand(len(R), 3), K.expand(len(R), 3, 3)),
        tri,
        size,
    )
    Q = z.flatten(1)
    countpix = (Q > 0).sum(1).float()
    cdf = (Q > 0).long().cumsum(1)
    ranks = (
        (torch.arange(count, device=xyz.device) + 0.5)[None] * countpix[:, None] / count
    ).long() + 1
    pix = torch.searchsorted(cdf, ranks).clamp_max(size * size - 1)
    Z = Q.gather(1, pix)
    nx = (pix % size - (size - 1) / 2) * Z / fx
    ny = (pix // size - (size - 1) / 2) * Z / fx
    pts = torch.stack([nx, ny, Z - d], -1)
    return pts


def palette(mesh):
    if mesh.visual.kind == "texture":
        im = getattr(mesh.visual.material, "image", None)
        if im is None:
            return None
        pixels = np.asarray(im.convert("RGB"), float)[::8, ::8].reshape(-1, 3)
    elif mesh.visual.kind == "vertex":
        pixels = np.asarray(mesh.visual.vertex_colors[:, :3], float)
    else:
        return None
    pixels = pixels[(pixels.mean(1) > 20) & (pixels.mean(1) < 245)]
    if len(pixels) < 24:
        return None
    return np.median((pixels + 25) / (pixels.mean(1, keepdims=True) + 25), axis=0)


def templates(model, device, depth):
    mesh, meta = model
    xyz, tri, center, d = bank_for({0: model}, device)[0]
    chunks = []
    for r in directions(224, device).split(
        max(1, min(192, 2800000 // max(len(xyz), len(tri))))
    ):
        chunks.append(samples(xyz, tri, center, d, r))
    points = torch.cat(chunks)
    if not depth:
        points[:, :, 2] = 0
    features = []
    scales = []
    for q in twist(24, device).split(4):
        p = (points[:, None] @ q[None].mT).flatten(0, 1)
        feat, _, scale, _ = descriptor(p, torch.ones_like(p[:, :, 0]))
        features.append(feat if depth else feat[:, :225])
        scales.append(scale)
    return torch.cat(features).half(), torch.cat(scales), palette(mesh)


def describe(v, det, device):
    y, x = np.nonzero(det.mask)
    idx = np.linspace(0, len(x) - 1, 640).astype(int)
    y, x = y[idx], x[idx]
    rgb = v.rgb[y, x].astype(float)
    color = np.median((rgb + 25) / (rgb.mean(1, keepdims=True) + 25), axis=0)
    z = v.depth[y, x] if v.depth is not None else np.zeros(len(x))
    has_depth = np.count_nonzero(z > 20) > 320
    if has_depth:
        median = np.median(z[z > 20])
        valid = (z > 20) & (abs(z - median) < 0.2 * median)
        z = np.where(valid, z, median)
    else:
        valid = np.ones(len(x), bool)
        z = np.full(len(x), 1000.0)
    pts = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(v.K).T * z[:, None]
    feat, _, scale, _ = descriptor(
        torch.tensor(pts[None], device=device, dtype=torch.float32),
        torch.tensor(valid[None], device=device),
    )
    return has_depth, feat[0] if has_depth else feat[0, :225], scale[0], color


def reconsider(engine, view, models, result, cache):
    """Query alternative CADs at existing mask sites, then verify by a new network pass."""
    dets = list(view.detections)
    changes = []
    attempts = 0
    if len(models) < 2 or len({d.source for d in dets}) > 1:
        return view, changes, attempts
    quality = np.zeros(len(dets))
    for p in result["poses"]:
        for _, j in p["evidence"].get("indices", []):
            quality[j] = max(quality[j], p["score"])
    for j, det in enumerate(dets):
        if (
            det.instance is not None
            or quality[j] >= 0.20
            or det.score <= 0.26
            or det.mask.sum() < 100
        ):
            continue
        depth, f, span, color = describe(view, det, engine.device)
        geometry, penalty = {}, {}
        for o, model in models.items():
            key = (o, depth)
            if key not in cache:
                if len(cache) >= 12:
                    cache.pop(next(iter(cache)))
                cache[key] = templates(model, engine.device, depth)
            bank, scales, c = cache[key]
            fit = (bank @ f.half()).float()
            if depth:
                fit -= 0.29 * torch.log(span / scales).abs() ** 1.3
            geometry[o] = float(fit.max())
            penalty[o] = (
                min(0.34, 0.4 * np.linalg.norm(c - color)) if c is not None else 0
            )
        # Compare like-for-like. Missing appearance is not evidence of a
        # perfect colour match, and a partly visible object may be multicoloured.
        scores = {o: geometry[o] - penalty[o] for o in models}
        shortlist = sorted(scores, key=scores.get, reverse=True)[:2]
        strongest = max(geometry, key=geometry.get)
        if strongest not in shortlist:
            shortlist.append(strongest)
        best = quality[j]
        for o in shortlist:
            if o == det.oid or (
                scores[o] < scores[det.oid] - 0.04 and geometry[o] < geometry[det.oid]
            ):
                continue
            alt = replace(det, oid=o)
            trial = engine.predict(
                Observation([replace(view, detections=[alt])], {o: models[o]})
            )
            attempts += 1
            q = max((p["score"] for p in trial["poses"]), default=0.0)
            if q > max(0.20, best * 1.35) and q > quality[j] + 0.10:
                dets[j] = alt
                best = q
        if dets[j].oid != det.oid:
            changes.append(dict(mask=j, previous=det.oid, current=dets[j].oid))
    return replace(view, detections=dets), changes, attempts
