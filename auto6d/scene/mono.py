"""Single-image subpixel silhouette registration with angular-block validation."""

import torch
import numpy as np
from torch.nn import functional as F
from pose6d.v11f_render import project, raster
from ..contours import bank_for
from ..appearance import _model_color
from ..rgb import repeated as phase
from ..rgb.surface import calibration, estimate
from ..rgb.certainty import camera_bias
from tools.cad_key import appearance_key
from pathlib import Path
import json
from collections import Counter, defaultdict
from scipy.spatial.transform import Rotation
import math

SIDE = 208


def smooth(x, r):
    return F.avg_pool2d(x, 2 * r + 1, 1, r)


def rim(z, margin=2):
    m = (z > 0).float()[:, None]
    sm = smooth(smooth(m, 1), 2)[:, 0]
    dx = sm.roll(-1, -1) - sm.roll(1, -1)
    dy = sm.roll(-1, -2) - sm.roll(1, -2)
    edge = (1 - m) * F.max_pool2d(m, 3, 1, 1)
    coords = torch.arange(SIDE, device=z.device)
    ok = (coords > margin) & (coords < SIDE - margin)
    mask = (
        edge[:, 0] * (dx.square() + dy.square()) * ok[None, None, :] * ok[None, :, None]
    )
    quality, ix = mask.flatten(1).topk(680, sorted=False)
    depth = F.max_pool2d(z[:, None], 3, 1, 1).flatten(1).gather(1, ix)

    def get(a):
        return a.flatten(1).gather(1, ix)

    v = torch.stack([get(dx), get(dy)], -1)
    norm = v.norm(dim=-1)
    normal = v / (norm[..., None] + 1.0e-8)
    xy = torch.stack([ix % SIDE, ix // SIDE], -1).float()
    xy += (
        normal
        * ((0.5 - get(sm)) * 2 / norm.clamp_min(0.18)).clamp(0.14, 1.15)[..., None]
    )
    return xy, normal, (quality > 0.025), depth


def refine(J, w, offset, valid, parity):
    N, M = w.shape
    # Independent angular folds and a shared solution all see the same linearized image.
    a = torch.stack([parity, 1.0 - parity, torch.ones_like(parity)], dim=1)
    w = (w * valid)[:, None, :] * a
    A = J[:, None, :, :]
    rhs = offset[:, None, :, None]
    delta = J.new_zeros((N, 3, 3, 1))
    count = w.sum(-1)
    diag = torch.diag(J.new_tensor([0.015, 0.015, 0.011]))
    for scale in (3.0, 2.0, 1.4, 0.95):
        residual = (A @ delta - rhs)[..., 0]
        robust = w / (1.0 + (residual / scale) ** 2)
        l = A.mT * robust[:, :, None, :]
        H = l @ A + diag * count.clamp_min(14.0)[:, :, None, None]
        d, rc = torch.linalg.solve_ex(H, l @ rhs)
        delta = torch.where((rc == 0)[..., None, None] & d.isfinite(), d, 0.0)
    return delta[..., 0], count


def registration(gray, bank, K, labels, R, T):
    n = len(labels)
    h, w = gray.shape[-2:]
    C = T + (R @ torch.stack([bank[k][2] for k in labels])[..., None])[..., 0]
    d = T.new_tensor([bank[k][3] for k in labels])
    center = C @ K.mT
    pivot = center[:, :2] / C[:, 2:].clamp_min(10)
    projd = (d * K[0, 0] / C[:, 2].clamp_min(10.0)).clamp(8.0, 3000.0)
    step = 1.37 * projd / SIDE
    transform = K[None].expand(n, -1, -1).clone()
    transform[:, :2] /= step[:, None, None]
    transform[:, :2, 2] += (SIDE - 1) * 0.5 - pivot / step[:, None]
    z = T.new_zeros((n, SIDE, SIDE))
    for o in sorted(set(labels)):
        selected = [i for i, k in enumerate(labels) if o == k]
        v, f = bank[o][:2]
        chunk = max(1, 2200000 // max(len(v), len(f)))
        for k in range(0, len(selected), chunk):
            b = selected[k : k + chunk]
            z[b] = raster(project(v, R[b], T[b], transform[b]), f, SIDE)[0]
    xy, normal, valid, surface = rim(z)
    lever = (xy - (SIDE - 1) * 0.5) * step[:, None, None]
    points = pivot[:, None, :] + lever
    radius = (0.017 * projd + 2.2).clamp(3.0, 8.5)
    delta = torch.arange(-9, 10, device=T.device, dtype=T.dtype)[None, None]
    inc = radius[:, None, None] / 8.0
    line = points[:, :, None, :] + normal[:, :, None, :] * (delta * inc)[..., None]
    domain = (line + 0.5) * T.new_tensor([2.0 / w, 2.0 / h]) - 1.0
    obs = F.grid_sample(
        gray.expand(n, -1, -1, -1), domain, padding_mode="border", align_corners=False
    )
    valid &= (domain.abs().amax((-1, -2)) < 0.997) & (C[:, 2:] > d[:, None] * 0.54)
    # RGB vector gradient along the rendered contour's normal.
    grad = (obs[..., 2:] - obs[..., :-2]).square().mean(1).sqrt()
    s = delta[:, :, 1:-1] * inc
    emphasis = (grad - 0.018).clamp(0, 0.28) / (
        1 + (s / (radius[:, None, None] * 0.84)) ** 2
    )
    peak, idx = emphasis.max(-1, keepdim=True)
    air = (
        delta[:, :, 1:-1] - delta[:, :, 1:-1].expand(n, idx.shape[1], -1).gather(2, idx)
    ).abs()
    second = (emphasis * (air >= 4)).amax(-1)
    weight = (peak[..., 0] - 0.85 * second).clamp(0, 0.19) / 0.19
    nearby = grad * (air <= 2)
    offset = (s * nearby).sum(-1) / nearby.sum(-1).clamp_min(0.0001)
    effect = (C[:, 2:] / surface.clamp_min(30.0)).clamp(0.0, 2.0)
    lever_unit = projd[:, None] * 0.35
    J = effect[..., None] * torch.cat(
        [normal, -(lever * normal).sum(-1, keepdim=True) / lever_unit[:, :, None]], -1
    )
    angle = torch.atan2(lever[..., 1], lever[..., 0])
    sector = (angle * (8.0 / np.pi) + 8.0).long() % 16
    delta, count = refine(J, weight, offset, valid, (sector % 2).float())
    q = grad / (grad + 0.072)

    def edge_fit(move):
        predicted = (J @ move[..., None])[..., 0]
        raw = (
            q * torch.exp(-0.5 * ((s - predicted[..., None]) / (1.0 + inc * 0.3)) ** 2)
        ).amax(-1)
        bg = 0.5 * (q[..., :4].amax(-1) + q[..., -4:].amax(-1))
        return ((raw - 0.60 * bg) * valid).sum(1) / valid.sum(1).clamp_min(70)

    full = delta[:, 2]
    edge0 = edge_fit(torch.zeros_like(full))
    edge1 = edge_fit(full)
    gain = edge1 - edge0
    unity = (delta[:, 0] - delta[:, 1]).norm(dim=1)
    # Usable motion is symmetric and visible across many independent portions of the object.
    bins = T.new_zeros((n, 16)).scatter_add_(1, sector, weight * valid)
    bins = (bins > 1.25).sum(1)
    conf = (1.0 / (1.0 + (unity / 1.8) ** 2)) * (bins / 10.0).clamp_max(1.0)
    conf *= ((edge1 - 0.09) / 0.22).clamp(0.0, 1.0)
    alpha = conf * ((gain + 0.0003) / 0.012).clamp(0.0, 1.0)
    stepz = (full[:, 2] / lever_unit[:, 0]).clamp(-0.062, 0.062)
    shifts = C * stepz[:, None]
    shifts[:, :2] += full[:, :2].clamp(-4.0, 4.0) * C[:, 2:] / K[:2, :2].diag()
    quality = torch.stack(
        [edge0, edge1, gain, conf, alpha, stepz, bins, unity, projd], 1
    )
    return torch.cat([shifts, quality], 1).nan_to_num(0.0, 0.0, 0.0).cpu().numpy()


def calibrate(q, R, t, labels, config, measure):
    C = t + (R @ np.stack([config[o]["center"] for o in labels])[..., None])[..., 0]
    delta = measure[:, :3]
    edge0, edge1, gain, conf, alpha, stepz, bins, unity, projd = measure[:, 3:].T
    # The measured silhouette has a common offset in some optics. Preserve
    # metric calibration and estimate only differential corrections there.
    active = (q > 0.16) & (conf > 0.45) & (edge1 > 0.20) & (bins > 8)
    centers = []
    for o in set(labels[active]):
        ids = np.flatnonzero(active & (labels == o))
        if len(ids):
            centers.append(float(stepz[ids[np.argmax(q[ids])]]))
    shared = float(np.median(centers)) if len(centers) >= 3 else 0.0
    color = np.array([config[o]["surface"] for o in labels], float)
    reliability = np.clip((edge1 - 0.06) / 0.26, 0, 1) * np.clip(projd / 77.0, 0, 1)
    trusted = (0.34 + 0.66 * color) * reliability * alpha
    ell = np.clip((edge1 - 0.26) * 2.4 + (conf - 0.60) * 0.32, -0.48, 0.48)
    shift = delta - C * shared
    a = 0.58 * trusted
    q = q * np.exp(ell * (0.44 + 0.40 * color) * (projd > 0))
    candidate = t + shift * a[:, None]
    return q, np.where((candidate[:, 2] > 0)[:, None], candidate, t)


def combine(r, rec, stats, bias):
    if rec is None:
        return r
    # Rotation search proposes orientation alternatives about a transverse
    # object axis. Require independent agreement on colour and overlap.
    s = float(r["score"])
    fit, intensity, hue, detail, absolute, cover, sim, px = rec[27:35]
    q0 = rec[35]
    rotate = bool(rec[24])
    move = bool(rec[25])
    stats["tested"] += 1
    if rotate:
        if (
            (fit < 0.155 and not move)
            or fit - q0 < 0.057
            or rec[26] < 0.09
            or px < 230
            or cover < 0.62
            or (absolute < 0.49 and detail < 0.25)
        ):
            return r
        if s > 0.78 and (fit < 0.32 or fit - q0 < 0.12):
            return r
        stats["rotated"] += 1
    result = dict(r)
    R = np.reshape(rec[:9], (3, 3))
    t = np.array(rec[9:12])
    if move and fit > 0.14:
        # The original calibrated camera may have a common optical offset
        # relative to the supplied model. Retain that prior along the ray.
        omega = Rotation.from_matrix(np.reshape(rec[12:21], (3, 3)) @ R.T).as_rotvec()
        delta = np.array(rec[21:24]) - t
        if np.linalg.norm(omega) < 0.11 and abs(delta[2]) < 0.075 * t[2]:
            w = min(0.78, 0.24 + 0.95 * fit)
            R = Rotation.from_rotvec(w * omega).as_matrix() @ R
            along = t * (delta[2] / t[2])
            t = t + w * (delta - 0.84 * bias * along)
            stats["adjusted"] += 1
    if (
        t[2] <= 0
        or abs(np.linalg.det(R) - 1) > 0.002
        or abs(R @ R.T - np.eye(3)).max() > 0.002
    ):
        return r
    if move or rotate:
        result["R"] = R.ravel().tolist()
        result["t"] = t.tolist()
    trust = min(1.0, px / 900.0) * min(1.0, cover / 0.84)
    confidence = 0.71 * fit + 0.29 * detail
    rank = trust * (
        1.15 * np.clip(confidence - 0.285, -0.16, 0.42)
        + 0.32 * np.clip(absolute - 0.59, -0.27, 0.33)
    )
    if rotate:
        rank += trust * min(0.38, max(0.0, fit - q0))
    if rank:
        result["score"] = float(s * math.exp(rank))
        stats["rescored"] += 1
    return result


def catalog_prior(models):
    """Use only synthetic trials bound to this geometry and appearance."""
    records = json.loads(
        (Path(__file__).parents[1] / "rgb/render_trials.json").read_bytes()
    )["trials"]
    calib = {}
    for o, (mesh, _) in models.items():
        if mesh.visual.kind in ("vertex", "texture"):
            bias, errors = calibration(records.get(appearance_key(mesh), []))
            if errors:
                calib[o] = (bias, errors)
    flat = [e for _, errors in calib.values() for e in errors]
    center, mad = estimate(flat)
    shrink = center**2 / (center**2 + 0.0008**2 + mad**2 / max(1, len(flat)))
    return (
        calib,
        float(np.clip(-7.5 * center * shrink, -0.04, 0.04)),
        float(np.clip((len(flat) / 8 - 3) / 13, 0, 1)),
    )


def correct_range(prior, trace, labels, R, t, config):
    calib, shift, gain = prior
    samples = {o: calib[o][1] for o in set(labels) if o in calib}
    if not samples or gain <= 0:
        return t
    shared = (
        camera_bias(dict(samples=samples, photo=trace.get("photo", 0)))
        if trace.get("scale_consensus")
        else None
    )
    offsets = []
    for o in labels:
        if o not in samples:
            offsets.append(0.0)
            continue
        previous = 0.0
        if trace:
            previous = calib[o][0] if shared is None else shared
            if trace.get("scale_vote"):
                vote, w = trace["scale_vote"]
                previous = (1 - w) * previous + w * vote
        offsets.append((shift - previous) * gain)
    centers = (
        t + (R @ np.stack([config[o]["center"] for o in labels])[..., None])[..., 0]
    )
    corrected = t + centers * np.expm1(np.array(offsets)[:, None])
    return np.where(corrected[:, 2:] > 0, corrected, t)


@torch.inference_mode()
def enhance(view, models, rows, device, trace, prior):
    """Refine an RGB-only frame using independently validated silhouette sectors and texture."""
    if not rows or view.depth is not None:
        return rows, {}

    def tensor(x):
        return torch.tensor(np.asarray(x), device=device, dtype=torch.float32)

    labels = np.array([p["obj_id"] for p in rows])
    q = np.array([p["score"] for p in rows], float)
    R = np.stack([p["R"] for p in rows]).reshape(-1, 3, 3)
    t = np.stack([p["t"] for p in rows])
    ids = np.argsort(-q, kind="stable")[:36]
    ids = ids[q[ids] > 0.007]
    if not len(ids):
        return rows, {}
    active = {o: models[o] for o in set(labels[ids])}
    bank = bank_for(active, device)
    config = {
        o: dict(
            center=models[o][0].bounds.mean(0),
            surface=models[o][0].visual.kind in ("vertex", "texture"),
        )
        for o in set(labels)
    }
    t = correct_range(prior, trace, labels, R, t, config)
    image = tensor(view.rgb).permute(2, 0, 1) / 255
    K = tensor(view.K)
    measures = np.zeros((len(rows), 12))
    measures[ids] = registration(
        image[None], bank, K, labels[ids].tolist(), tensor(R[ids]), tensor(t[ids])
    )
    score, shifted = calibrate(q, R, t, labels, config, measures)
    out = [
        dict(p, t=u.tolist(), score=float(s)) for p, u, s in zip(rows, shifted, score)
    ]
    stats = Counter(
        contour_checked=len(ids),
        catalog_gain=prior[2],
        contour_moved=int(np.sum(np.linalg.norm(shifted - t, axis=1) > 1.0e-4)),
    )
    groups = defaultdict(list)
    for i in ids:
        if q[i] >= 0.024:
            groups[labels[i]].append(int(i))
    for o, ii in groups.items():
        dets = [det for det in view.detections if det.oid == o]
        mesh, info = models[o]
        tex = _model_color(mesh, device)
        if not dets or tex is None or (len(ii) < 3 and q[ii[0]] < 0.077):
            continue
        ctx = phase.bank(mesh, info, device)
        if ctx is None:
            ctx = (*bank[o], tex, torch.eye(3, device=device)[None])
        if len(ii) < 3:
            ctx = (*ctx[:-1], ctx[-1][:1])
        region = phase.Region(dets, device)
        for start in range(0, min(16, len(ii)), 6):
            records = phase.evaluate(
                ctx, ii[:16][start : start + 6], out, region, image, K
            )
            for idx, rec in records.items():
                if np.isfinite(rec).all():
                    out[idx] = combine(out[idx], rec, stats, prior[2])
    return out, dict(stats)
