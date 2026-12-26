"""Subpixel contour alignment and texture verification for a single RGB image."""

from collections import Counter, defaultdict

import numpy as np
import torch

from ..appearance import _model_color
from ..rgb import repeated as phase


def texture(obs, poses, dev):
    view = obs.views[0]
    if len(obs.views) != 1 or view.depth is not None:
        raise ValueError("expected pure single RGB")
    out = [dict(row) for row in poses]
    stats = Counter()
    masks = defaultdict(list)
    groups = defaultdict(list)
    for d in view.detections:
        masks[d.oid].append(d)
    for i in sorted(range(len(poses)), key=lambda i: -poses[i]["score"])[:48]:
        row = poses[i]
        if row["score"] >= 0.012:
            groups[row["obj_id"]].append(i)
    for o, ids in groups.items():
        mesh, info = obs.models[o]
        if info.get("symmetries_continuous") or mesh.visual.kind not in ("vertex", "texture"):
            continue
        ctx = phase.bank(mesh, info, dev)
        if ctx is None:
            continue
        image = (
            torch.as_tensor(np.ascontiguousarray(view.rgb), device=dev).float().permute(2, 0, 1) / 255
        )
        region = phase.Region(masks[o], dev)
        stats["tested"] += len(ids)
        for j in range(0, len(ids), 8):
            match = phase.evaluate(ctx, ids[j : j + 8], poses, region, image, image.new_tensor(view.K))
            for i, entry in match.items():
                phase._apply(out[i], entry, stats)
    return out, dict(stats)


def prepare(mesh, info, device):
    def tensor(x):
        return torch.tensor(np.asarray(x), device=device, dtype=torch.float32)

    tex = _model_color(mesh, device)
    if tex is None:
        return None
    ctx = phase.bank(mesh, info, device)
    if ctx is not None:
        return ctx
    return (
        tensor(mesh.vertices),
        torch.tensor(np.array(mesh.faces), dtype=torch.long, device=device),
        tensor(mesh.bounds.mean(0)),
        float(info["diameter"]),
        tex,
        torch.eye(3, device=device)[None],
    )


def image_fit(models, rows, view, arena, device):
    labels = np.asarray([p["obj_id"] for p in rows])
    R = np.asarray([p["R"] for p in rows]).reshape(-1, 3, 3)
    q = np.asarray([p["score"] for p in rows])
    t = np.asarray([p["t"] for p in rows])

    def tensor(x):
        return torch.tensor(np.asarray(x), device=device, dtype=torch.float32)

    candidates = defaultdict(list)
    occupied = defaultdict(list)
    for n in np.argsort(-q, kind="stable")[:48]:
        o = labels[n]
        if q[n] < 0.024 or models[o][0].visual.kind not in ("vertex", "texture"):
            continue
        m, h = models[o]
        center = R[n] @ m.bounds.mean(0) + t[n]
        if center[2] < h["diameter"] * 0.65:
            continue
        r = occupied[o]
        if any(np.linalg.norm(center - u) < h["diameter"] * 0.19 for u in r):
            continue
        if q[n] > 0.07:
            r.append(center)
        candidates[o].append(int(n))
    pending = {}
    repeat = max(map(len, occupied.values()), default=0) >= 3
    for o, ids in candidates.items():
        if o not in arena:
            arena[o] = prepare(*models[o], device)
        ctx = arena[o]
        if ctx is None:
            continue
        if not repeat and q[ids[0]] < 0.077:
            continue
        pending[o] = ids[:16]
    if not pending:
        return {}
    arr = tensor(view.rgb).permute(2, 0, 1) / 255
    K = view.K
    pred = {}
    for o, ii in pending.items():
        detections = [d for d in view.detections if d.oid == o]
        if not detections:
            continue
        ctx = arena[o]
        if not repeat:
            ctx = (*ctx[:-1], ctx[-1][:1])
        region = phase.Region(detections, device)
        for first in range(0, len(ii), 6):
            rec = phase.evaluate(ctx, ii[first : first + 6], rows, region, arr, tensor(K))
            for j, entry in rec.items():
                if np.isfinite(entry).all():
                    pred[j] = entry
    return pred


def combine_contour(q, R, t, adjusted, labels, config, measurements):
    """Subtract common contour drift along the ray before catalog calibration.

    Use the original CAD center to remove drift. The contour solver
    measures the residuals at the calibrated range.
    """
    center = t + (R @ np.stack([config[o]["center"] for o in labels])[..., None])[..., 0]
    delta = measurements[:, :3]
    _, edge, _, confidence, alpha, dz, bins, _, span = measurements[:, 3:].T
    active = (q > 0.16) & (confidence > 0.45) & (edge > 0.20) & (bins > 8)
    anchors = []
    for o in set(labels[active]):
        ids = np.flatnonzero(active & (labels == o))
        anchors.append(float(dz[ids[np.argmax(q[ids])]]))
    drift = float(np.median(anchors)) if len(anchors) >= 3 else 0.0
    surface = np.array([config[o]["surface"] for o in labels], float)
    reliability = np.clip((edge - 0.06) / 0.26, 0, 1) * np.clip(span / 77.0, 0, 1)
    trusted = (0.34 + 0.66 * surface) * reliability * alpha
    logit = np.clip((edge - 0.26) * 2.4 + (confidence - 0.60) * 0.32, -0.48, 0.48)
    scores = q * np.exp(logit * (0.44 + 0.40 * surface) * (span > 0))
    shifted = adjusted + (delta - center * drift) * (0.58 * trusted)[:, None]
    if not np.isfinite(shifted).all() or (shifted[:, 2] <= 0).any():
        raise ValueError("Invalid RGB contour adjustment")
    return scores, shifted
