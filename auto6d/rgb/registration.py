"""Single-view appearance registration with an explicit scale dimension.
Only image gradients, local CAD appearance and concurrent masks participate.
Scores are not calibrated probabilities. No class identities select parameters.
"""

import math
from collections import defaultdict, Counter
import numpy as np
import torch
from torch.nn import functional as F
from auto6d import appearance as app
from auto6d.edges import _rim
from tools.v11v_phase import render_crops
from .mask_sample import observed_mask, vector, update

S = app.SIDE


def features(y):
    # A modest high-pass band keeps printed fiducials while suppressing smooth shadows.
    rgb = F.avg_pool2d(y[None], 3, 1, 1)[0]
    high = rgb - F.avg_pool2d(rgb[None], 11, 1, 5)[0]
    hue = (rgb - rgb.mean(0)) / (rgb.mean(0) + 0.20)
    return torch.cat((high, hue * 0.18), 0)


def score_surface(color, z, scene, mask, ctr, k, diameter):
    h = z.shape[0]
    valid = (z > 0) & (mask > 0.4)
    live = F.avg_pool2d(valid[None, None].float(), 9, 1, 4)[0, 0] > 0.999
    ref = features(color)
    obs = features(scene)
    weight = ref.square().sum(0).sqrt().clamp_max(0.2) * live
    # Prefer samples with structure. Subsample deterministically over the raster.
    indices = (weight.flatten() > 0.018).nonzero().flatten()
    if len(indices) < 100:
        return None
    if len(indices) > 704:
        indices = indices[
            torch.linspace(0, len(indices) - 1, 704, device=z.device).long()
        ]
    pixel = torch.stack((indices % h, indices // h), -1).float()
    pivot = (k @ ctr)[:2] / ctr[2]
    lever = pixel - pivot
    depth = z.flatten()[indices]
    patches = ref.flatten(1)[:, indices]
    w = weight.flatten()[indices]
    bins = (torch.atan2(lever[:, 1], lever[:, 0]) * (6 / math.pi) + 6).long() % 12
    part = bins[None] == torch.arange(12, device=z.device)[:, None]
    amounts = (part * w).sum(1)
    if int((amounts > 0.25).sum()) < 5:
        return None
    w = w / amounts[bins].clamp_min(0.4)
    fold = (bins % 2).float()
    weights = torch.stack((w * fold, w * (1 - fold), w))
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
    sample = torch.cat((obs, mask[None]), 0)[None]
    radius = min(0.085, 0.24 * diameter / float(ctr[2]))
    if radius < 0.005:
        return None

    def evaluate(params):
        a = (ctr[2] / depth)[None]
        denom = (1 + a * params[:, 2, None]).clamp_min(0.25)
        loc = (
            pivot
            + (lever[None] + params[:, None, :2] * a[..., None]) / denom[..., None]
        )
        image = F.grid_sample(
            sample, (loc[None] + 0.5) * (2 / h) - 1, align_corners=False
        )[0]
        support = image[-1].clamp(0, 1)
        y = image[:-1]

        # Zero-mean normalized cross correlation per partition.
        def mean(z):
            return z @ weights.T

        xy = mean((y * patches[:, None]).sum(0))
        xx = mean(patches.square().sum(0))
        yy = mean(y.square().sum(0))
        a = mean(patches)[:, None]
        b = mean(y)
        ncc = (xy - (a * b).sum(0)) / (
            (xx - (a * a).sum(0)).clamp_min(0.0002)
            * (yy - (b * b).sum(0)).clamp_min(0.0002)
        ).sqrt()
        return (
            ncc
            - 0.12 * (1 - mean(support))
            - 0.0016 * params[:, :2].square().sum(1, keepdim=True)
            - 0.007 * (params[:, 2:] / radius).square()
        )

    axis = z.new_tensor([-2.8, -1.4, 0.0, 1.4, 2.8])
    start = torch.cartesian_prod(
        axis, axis, torch.linspace(-1.0, 1.0, 19, device=z.device) * radius
    )
    merit = evaluate(start)
    shifts = start[merit.argmax(0)]
    zero = merit.masked_fill(start[:, 2, None].abs() > 1e-7, -torch.inf).amax(0)
    grid = z.new_tensor([-0.7, -0.35, 0.0, 0.35, 0.7])
    tweak = shifts[-1] + torch.cartesian_prod(
        grid, grid, torch.linspace(-1.0, 1.0, 9, device=z.device) * radius / 8
    )
    precision = evaluate(tweak)
    refined = tweak[precision[:, 2].argmax()]
    quality = evaluate(refined[None])[0]
    if not bool(
        (quality[2] > 0.23)
        & (quality[2] > zero[2] + 0.003)
        & (quality[:2] > zero[:2] - 0.02).all()
        & (refined[2].abs() < 0.99 * radius)
        & ((shifts[:2, 2] - refined[2]).abs().max() < radius * 0.65)
    ):
        return None
    correction = refined[2] * ctr + F.pad(
        torch.linalg.solve(k[:2, :2], refined[:2]) * ctr[2], (0, 1)
    )
    gain = float(quality[-1] - zero[-1])
    return correction, float(refined[2]), gain, float(quality[2])


@torch.inference_mode()
def register(observation, rows, device):
    assert len(observation.views) == 1 and observation.views[0].depth is None
    v = observation.views[0]
    groups = defaultdict(list)
    for j, d in enumerate(v.detections):
        groups[d.oid].append(j)
    out = [dict(r) for r in rows]
    stats = Counter(poses=len(rows))
    cache = {}
    for ix in sorted(range(len(rows)), key=lambda n: -float(rows[n]["score"]))[:40]:
        row = rows[ix]
        q = float(row["score"])
        o = int(row["obj_id"])
        if q < 0.012:
            continue
        mesh, info = observation.models[o]
        if o not in cache:
            vertices = torch.tensor(
                np.asarray(mesh.vertices), device=device, dtype=torch.float32
            )
            f = torch.tensor(np.asarray(mesh.faces), device=device, dtype=torch.long)
            cache[o] = (
                vertices,
                f,
                app._model_color(mesh, device),
                vertices.new_tensor(mesh.bounds.mean(0)),
            )
        x, f, c, piv = cache[o]
        r = x.new_tensor(vector(row["R"])).reshape(3, 3)
        t = x.new_tensor(vector(row["t"]))
        ctr = r @ piv + t
        d = info["diameter"]
        if not bool(ctr[2] > d):
            continue
        K, l, step = app._crop(v, ctr.cpu().numpy(), d)
        if S * step < 40:
            continue
        k = x.new_tensor(K)
        if c is None:
            z = app._depth(x, f, r, t, k)
        else:
            rgb, buf = render_crops(x, f, c, r[None], t[None], k[None], S)
            z = buf[0, 0]
        hit = observed_mask(v, groups[o], z, l, step)
        if hit is None:
            continue
        m, count = hit
        scene = app._observe(v, v.detections[groups[o][0]].mask, l, step, device)
        scene[3] = m
        if float(app._dice(z, scene)) < 0.53:
            continue
        stats["sites"] += 1
        item = (
            score_surface(rgb[0], z, scene[:3], m, ctr, k, d) if c is not None else None
        )
        if item:
            delta, factor, gain, quality = item
            corr = app._depth(x, f, r, t + delta, k)
            if not bool(app._dice(corr, scene) > app._dice(z, scene) - 0.016):
                item = None
            else:
                stats["moved"] += 1
                out[ix] = update(row, None, t + 0.78 * delta)
    return out, stats
