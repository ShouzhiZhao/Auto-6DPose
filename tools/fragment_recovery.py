"""Recover an absent class from same-frame, co-located weak fragments."""

from dataclasses import replace
from collections import Counter, defaultdict
import numpy as np
import torch
from pycocotools import mask as coco
from .disk_verification import _decode, _sum, _pool, render
from .pose_recovery import _ensure_meshes


def automatic(raw, used):
    """One proposal per absent CAD. Do not assume a particular detector."""
    if not raw:
        return [], Counter()
    by_class = defaultdict(list)
    high = Counter()
    for j, g in enumerate(raw):
        by_class[g["oid"]].append(j)
        high[g["src"]] = max(high[g["src"]], g["score"])
    prior = {g["oid"] for g in used}
    a = np.array([sum(r["seg"]["counts"][1::2]) for r in raw], dtype=np.float64)
    source = np.array([g["src"] for g in raw])
    labels = np.array([g["oid"] for g in raw])
    masks = coco.frPyObjects([g["seg"] for g in raw], *raw[0]["seg"]["size"])
    out = []
    stats = Counter()
    for oid, ix in sorted(by_class.items()):
        if oid in prior:
            continue
        stats["absent"] += 1
        if len(set(source[ix])) != 1:
            continue
        stats["single"] += 1
        maximum = high[source[ix[0]]]
        if maximum <= 0 or max(raw[j]["score"] for j in ix) > 0.20 * maximum:
            continue
        stats["weak"] += 1
        if len(ix) < 2:
            continue
        stats["multi"] += 1
        iou = coco.iou([masks[i] for i in ix], masks, [0] * len(raw))
        intersection = iou * (a[ix, None] + a[None]) / (1 + iou)
        fraction = intersection / a[ix, None]
        ratio = a[None] / a[ix, None]
        valid = (
            (fraction >= 0.60) & (ratio >= 1.4) & (ratio <= 4.0) & (labels[None] != oid)
        )
        options = np.flatnonzero(valid.sum(0) >= 2)
        stats["alternatives"] += len(options)
        if not len(options):
            continue

        # Choose the most corroborated expansion. Near ties favour higher
        # inclusion and overlap; source scores are not compared across labels.
        def quality(j):
            take = valid[:, j]
            return (
                int(take.sum()),
                float(fraction[take, j].mean()),
                float(iou[take, j].mean()),
                -int(j),
            )

        j = int(max(options, key=quality))
        chosen = raw[j]
        refs = [ix[v] for v in np.flatnonzero(valid[:, j])]
        out.append(
            dict(
                chosen,
                oid=int(oid),
                role="label_swap",
                original_oid=chosen["oid"],
                original_frame_index=j,
                weak_source=str(source[ix[0]]),
                weak_indices=refs,
                weak_count=len(ix),
                original_peak_ratio=float(max(raw[j]["score"] for j in ix) / maximum),
                covered_ratio=quality(j)[1],
                box=list(map(int, coco.toBbox(masks[j]))),
            )
        )
        stats["requested_probes"] += 1
    return out, stats


def verify(sensor, cad, g, p):
    if p is None or p["score"] <= 0:
        return None
    rgb, z, K = sensor
    dep = z[0, 0]
    h, w = dep.shape
    valid = (dep > 0) & (dep < 65535) & dep.isfinite()
    a = K.new_tensor(p["R"]).reshape(1, 3, 3)
    t = K.new_tensor(p["t"]).reshape(1, 3)
    model = render.raster(
        render.project(cad[0], a, t, K[None]), cad[1].int(), max(h, w)
    )[0][:, :h, :w]
    known = (model > 0) & valid
    delta = dep - model
    visible = known & (delta >= -15)
    fit = visible & (delta.abs() <= 15)
    interior = visible & (_pool((model <= 0).float()) < 0.5)
    mask = torch.as_tensor(_decode(g, h, w), device=dep.device).bool() & valid
    m, v, f, u, far, ix, both = (
        torch.stack(
            [
                _sum(x)
                for x in [
                    model > 0,
                    visible,
                    fit,
                    interior,
                    interior & (delta > 30),
                    visible & mask,
                    visible | mask,
                ]
            ]
        )
        .flatten()
        .tolist()
    )
    if (
        u < max(128, 0.10 * m)
        or f < max(1, 0.80 * v, 0.20 * m)
        or far > 0.10 * u
        or ix < 0.50 * both
    ):
        return None
    # Discount ambiguous labels. A single source cannot cast independent votes.
    conf = p["score"] * g["original_peak_ratio"] * (ix / both) * (f / v)
    return dict(p, score=float(conf)) if conf > 0 else None


@torch.inference_mode()
def recover(runner, poses):
    stats = dict(requests=0, accepted=0)
    if runner.config["stack"] != "peaks":
        return poses, stats
    app, frame, db = runner.app, runner.frame, runner.db
    source, _ = automatic(frame.source_rows, runner._dense_used)
    if not source:
        return poses, stats
    _ensure_meshes(app, frame, source)
    sensor = db.frame(*runner.key)
    output = list(poses)
    for g in source:
        oid = g["oid"]
        row = dict(g, id=0, cluster=0, src=app.post.SOURCES[0], unified_prior=1.0)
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
        stats["requests"] += 1
        if result:
            accepted = verify(
                sensor, db.cad(oid)[0], g, max(result, key=lambda p: p["score"])
            )
            if accepted:
                output.append(accepted)
                stats["accepted"] += 1
    runner.stats["requests"] += stats["requests"]
    return output, stats
