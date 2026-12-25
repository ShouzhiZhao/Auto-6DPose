"""Single-frame recovery for crowded, rotationally symmetric thin parts.

Re-evaluate unused prompts independently. Only expand the set at separate
surface locations with a plausible depth layer and an observable contour.
"""

from collections import Counter
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from pose6d import v11f_render as render
from . import v11dense_disk as fit, v11dense_weak as weak


def _pool(x, k=3):
    return F.max_pool2d(x, k, 1, k // 2)


def _sum(x):
    return x.sum((-1, -2), dtype=torch.float32)


def _decode(g, H, W):
    counts = g["seg"]["counts"]
    if list(g["seg"]["size"]) != [H, W]:
        raise ValueError("Invalid sensor dimensions")
    return np.repeat((np.arange(len(counts)) % 2).astype("u1"), counts).reshape(
        H, W, order="F"
    )


def measure(sensor, cad, shape, poses, masks):
    rgb, z, K = sensor
    H, W = z.shape[-2:]
    depth = z[0, 0]
    valid = depth.isfinite() & (depth > 0) & (depth < 65535)
    depth = torch.where(valid, depth, 0.0)
    gray = rgb.mean(1)
    center, axis, _, _, r, thick, _ = shape
    tol = min(5.0, 2.5 * thick)
    near = (
        _pool(depth[None]) + _pool(-depth.masked_fill(~valid, torch.inf)[None]) > tol
    ) | (_pool(gray) + _pool(-gray) > 0.13)
    edges = _pool(near.float(), 5) > 0.5
    rt = K.new_tensor([list(p["R"]) + list(p["t"]) for p in poses])
    R, t = rt[:, :9].reshape(-1, 3, 3), rt[:, 9:]
    pos = R @ center + t
    norm = R @ axis
    d = pos[:, None] - pos[None]
    along = (d * norm[:, None]).sum(-1).abs()
    close = (
        (d.norm(dim=2) < 0.20 * r)
        & (torch.maximum(along, along.T) < 0.35 * thick)
        & ((norm @ norm.T).abs() > 0.92)
    )
    stats, footprints = [], []
    old = len(poses) - len(masks)
    for i in range(0, len(poses), 12):
        end = min(i + 12, len(poses))
        model = render.raster(
            render.project(cad[0], R[i:end], t[i:end], K[None]), cad[1].int(), max(H, W)
        )[0][:, :H, :W]
        fg = model > 0
        interior = _pool((~fg).float()) < 0.5
        delta = depth - model
        seen = fg & valid & (delta >= -tol)
        support = seen & (delta <= tol)
        tight = support & (delta.abs() <= 0.55 * thick)
        rim = seen & ~interior
        inner = seen & interior
        agree = torch.zeros_like(model[:, 0, 0])
        if end > old:
            a = max(i, old)
            pixels = (
                torch.as_tensor(
                    np.stack([_decode(g, H, W) for g in masks[a - old : end - old]]),
                    device=K.device,
                ).bool()
                & valid
            )
            agree[a - i :] = _sum(pixels & seen[a - i :]) / _sum(
                pixels | seen[a - i :]
            ).clamp_min(1)
        stats.append(
            torch.stack(
                [
                    _sum(fg),
                    _sum(seen),
                    _sum(inner),
                    _sum(support),
                    _sum(inner & (delta > 2 * tol)),
                    _sum(rim),
                    _sum(rim & edges),
                    _sum(tight),
                    agree,
                ],
                1,
            )
        )
        footprints.append(support.flatten(1))
    a = torch.cat(footprints).float()
    same = a @ a.T
    total = a.sum(1)
    overlap = same / (total[:, None] + total[None] - same).clamp_min(1)
    return torch.cat(stats).tolist(), overlap.cpu().numpy(), close.cpu().numpy()


def accept(sensor, db, poses, masks, guesses):
    if len(masks) != len(guesses):
        raise ValueError("One proposal per mask expected")
    stats = dict(added=0, suppressed=0, requests=len(masks), groups=[])
    out = list(poses)
    for oid in sorted({g["oid"] for g in masks}):
        cad = db.cad(oid)[0]
        shape = fit._disk(cad[0], cad[3], db.info[str(oid)])
        if shape is None:
            continue
        idx = [i for i, p in enumerate(out) if p["obj_id"] == oid]
        ids = [i for i, g in enumerate(masks) if g["oid"] == oid]
        prior = [out[i] for i in idx]
        requests = [masks[i] for i in ids]
        trial = [guesses[i] for i in ids]
        if any(
            p["obj_id"] != oid
            or (p["scene_id"], p["im_id"]) != (g["scene"], g["image"])
            for p, g in zip(trial, requests)
        ):
            raise ValueError("Mismatched independent prompt")
        n = len(prior)
        rows = prior + trial
        info = dict(oid=int(oid), base=n, tried=len(ids), accepted=[], suppressed=[])
        metrics, overlap, close = measure(sensor, cad, shape, rows, requests)
        keep = []
        for j in sorted(range(n), key=lambda x: -rows[x]["score"]):
            # Do not collapse two stacked disks or penalize an isolated weak mode.
            if any(close[j, k] and overlap[j, k] > 0.65 for k in keep):
                info["suppressed"].append(j)
                out[idx[j]] = dict(rows[j], score=0.05 * rows[j]["score"])
            else:
                keep.append(j)
                out[idx[j]] = rows[j]
        candidates = []
        for j in range(n, len(rows)):
            m, v, inner, f, far, rim, e, tight, iou = metrics[j]
            if (
                inner < max(128, 0.1 * m)
                or f < max(1, 0.8 * v, 0.2 * m)
                or far > 0.1 * inner
                or iou < 0.50
                or rim < 36
            ):
                continue
            contour = e / rim
            agreement = tight / v
            votes = requests[j - n]["votes"]
            if agreement < 0.45 or (
                contour < 0.5
                and not (agreement >= 0.82 and votes >= 2 and contour >= 0.30)
            ):
                continue
            # Independent known-mask scores lack class competition. Discount
            # low consensus and occlusion before merging into detections.
            q = (0.45 * agreement + 0.35 * contour + 0.20 * iou) * min(
                1.0, f / (0.55 * m)
            )
            score = min(0.4, rows[j]["score"]) * q * min(0.85, 0.25 + 0.12 * votes)
            if score > 0:
                candidates.append((score, j))
        for score, j in sorted(candidates, reverse=True):
            if any(
                close[j, k] or overlap[j, k] >= 0.5 for k in set(keep).union(range(n))
            ):
                continue
            keep.append(j)
            out.append(dict(rows[j], score=float(score)))
            info["accepted"].append(j - n)
        stats["added"] += len(info["accepted"])
        stats["suppressed"] += len(info["suppressed"])
        stats["groups"].append(info)
    return out, stats


@torch.inference_mode()
def enhance(runner, poses):
    frame, app, db = runner.frame, runner.app, runner.db
    empty = dict(added=0, suppressed=0, requests=0, groups=[])
    # Only the untextured path. Check cheap necessary conditions first.
    if runner.config["stack"] != "focus_peaks" or not frame.source_rows:
        return poses, empty
    counts = Counter(g["oid"] for g in frame.source_rows)
    eligible = set()
    for oid in sorted({p["obj_id"] for p in poses}):
        meta = db.info[str(oid)]
        if (
            counts[oid] < weak.MIN_CANDIDATES
            or len(meta.get("symmetries_continuous", ())) != 1
        ):
            continue
        cad = db.cad(oid)[0]
        if fit._disk(cad[0], cad[3], meta) is not None:
            eligible.add(oid)
    if not eligible:
        return poses, empty
    masks = [
        g
        for g in weak.novel(frame.source_rows, runner._dense_used)
        if g["oid"] in eligible
    ]
    if not masks:
        return poses, empty
    guesses = []
    for g in masks:
        row = dict(g, id=0, cluster=0, src=app.post.SOURCES[0], unified_prior=1.0)
        oid = row["oid"]
        sub = replace(
            frame,
            meshes={oid: frame.meshes[oid]},
            info={str(oid): frame.info[str(oid)]},
            rows=[row],
            prompts=[],
            mode="known_mask",
            detector_seconds={},
            base_count=1,
            source_rows=None,
            model_root=None,
            catalog=None,
        )
        result = app.run_frame(runner.net, sub, runner.dev, stack="off")[0]
        guesses.append(max(result, key=lambda p: p["score"]) if result else None)
    pairs = [(g, p) for g, p in zip(masks, guesses) if p is not None]
    out, stats = accept(
        db.frame(*runner.key), db, poses, [g for g, p in pairs], [p for g, p in pairs]
    )
    stats["requests"] = len(masks)
    runner.stats["requests"] += len(masks)
    return out, stats
