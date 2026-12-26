"""Independent single-frame neural path. Uses no test-set statistics or class tables."""

from collections import defaultdict
from dataclasses import replace
import numpy as np
import torch
from pycocotools import mask as coco
from . import rotation_fusion as fusion


def select(rows, sources):
    """One unpruned stream, plus the best prompt of every class in the others."""
    result = []
    for src in sources:
        group = [g for g in rows if g["src"] == src]
        if src == "spot":
            result.extend(group)
            continue
        top = {}
        for g in group:
            if g["oid"] not in top or top[g["oid"]]["score"] < g["score"]:
                top[g["oid"]] = g
        result.extend(top[k] for k in sorted(top))
    return [dict(g, id=j) for j, g in enumerate(result)]


def normalized(rows):
    """Within this frame, match each detector's top scores to the SPOT scale."""
    scores = np.asarray([g["score"] for g in rows], dtype=np.float64).clip(0, 1)
    peaks = defaultdict(dict)
    for j, g in enumerate(rows):
        a = peaks[g["src"]]
        a[g["oid"]] = max(scores[j], a.get(g["oid"], 0.0))
    ref = sorted(peaks.get("spot", {}).values())
    if not ref:
        return scores
    names = np.asarray([g["src"] for g in rows])
    for src, mapping in peaks.items():
        if src == "spot":
            continue
        ids = names == src
        a = sorted(mapping.values())
        p = (
            np.searchsorted(a, scores[ids], "left")
            + np.searchsorted(a, scores[ids], "right")
        ) / (2 * len(a))
        scores[ids] = np.quantile(ref, p)
    return scores


def evidence(rows, sources, R, t, q):
    if not rows:
        return []
    norm = normalized(rows)
    groups = defaultdict(list)
    for i, g in enumerate(rows):
        if q[i] >= 0:
            groups[g["oid"]].append(i)
    out = []
    for oid, ids in groups.items():
        h, w = rows[ids[0]]["seg"]["size"]
        rle = coco.frPyObjects([rows[i]["seg"] for i in ids], h, w)
        overlap = coco.iou(rle, rle, [0] * len(ids))
        names = np.asarray([rows[i]["src"] for i in ids])
        votes = sum(overlap[:, names == s].max(1, initial=0.0) for s in sources) / len(
            sources
        )
        score = q[ids] * (0.35 + 0.65 * norm[ids]) * (0.4 + 0.6 * votes)
        active = np.ones(len(ids), bool)
        for j in np.argsort(-score, kind="stable"):
            if not active[j]:
                continue
            i = ids[j]
            active[overlap[j] > 0.5] = False
            out.append(
                dict(
                    scene_id=rows[i]["scene"],
                    im_id=rows[i]["image"],
                    obj_id=oid,
                    score=float(score[j]),
                    R=R[i].reshape(-1).tolist(),
                    t=t[i].tolist(),
                )
            )
    return out


def choose(pred):
    j = np.asarray(pred["selected_mode"])
    idx = np.arange(len(j)), j.clip(0)
    return (
        pred["mode_R"][idx].astype(float),
        pred["mode_t"][idx].astype(float) * 1000.0,
        np.where(j >= 0, pred["mode_probs"][idx], -1.0).astype(float),
    )


@torch.inference_mode()
def run(net, frame, db, dev, poses, raw_rows, sources):
    from . import inference_pipeline as app

    rows = select(raw_rows, sources)
    if not rows:
        return poses, dict(requests=0, extra=0)
    features = app.requests(replace(frame, rows=rows), dev, cache=db.input_cads)
    values = []
    for x in features:
        y = net(x)
        j = y["selected"].clamp_min(0)
        q = torch.where(y["valid"].any(), y["score"][j], -1.0)
        values.append(
            torch.cat((y["R"][j].reshape(9), y["t"][j], q.reshape(1))).float()
        )
    packet = torch.stack(values).cpu().numpy().astype(float)
    more = evidence(
        rows, sources, packet[:, :9], packet[:, 9:12] * 1000.0, packet[:, 12]
    )
    output, stats = fusion.fuse(poses, more, db)
    return output, dict(stats, requests=len(rows))
