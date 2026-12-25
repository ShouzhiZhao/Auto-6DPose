"""Inference on calibrated RGB-D frames. Label-free here means no target list or annotations.

Restore distinct locations, then try orphan segments with an alternative CAD when
ordinary recognition has little confidence. An association remains hypothetical
until it has passed the same neural pose model and sensor-space verification.
"""

from collections import defaultdict
import numpy as np
from pycocotools import mask as coco
from .v11lm_protect import novel
from . import v11w_masks as masks

FIVE = ("spot", "sam6d", "cnos", "muse", "nids")
SEVEN = FIVE + ("noctis", "clon")


def catalog(rows):
    peaks = {}
    for g in rows:
        k = (g["src"], g["oid"])
        if k not in peaks or peaks[k]["score"] < g["score"]:
            peaks[k] = g
    return list(peaks.values())


def offers(rows, prev, base, models, sources):
    """Bound per-image work independently of the number of supplied models."""
    members = [g for g in rows if g["src"] in sources]
    best = catalog(members)
    baseline = {o: 0.0 for o in models}
    for p in base:
        o = p["obj_id"]
        baseline[o] = max(baseline[o], p["score"])
    # Protect the top prediction for each detector / CAD at a distinct location.
    ix = novel(best, prev, sources=sources, limit=12)
    primary = [dict(best[i], role="winner") for i in ix]
    weak = sorted([j for j in models if baseline[j] < 0.28], key=baseline.get)[:4]
    if not weak:
        return primary
    h, w = members[0]["seg"]["size"]
    pp = members + prev
    rle = coco.frPyObjects([g["seg"] for g in pp], h, w)
    area = np.asarray([sum(g["seg"]["counts"][1::2]) for g in members], dtype=float)
    iou = coco.iou(rle[: len(members)], rle, [0] * len(rle))
    n = len(members)
    lab = np.array([g["oid"] for g in pp])
    conf = np.asarray([g["score"] for g in members])
    names = np.asarray([g["src"] for g in members])
    agreement = np.zeros(n)
    cls = np.zeros(n)
    scale = np.zeros(n)
    for name in sources:
        use = names == name
        if use.any():
            scale[use] = masks._normalize(conf[use])
            mat = iou[:, :n][:, use]
            agreement += mat.max(1) / len(sources)
            cls += (mat * (lab[:n, None] == lab[:n][None, use])).max(1) / len(sources)
    # An alternative CAD is most useful on masks where several segmenters see
    # a site, but the class is uncertain or no high-confidence pose owns it.
    trusted = np.asarray([baseline.get(g["oid"], 0) for g in members])
    strength = cls * trusted * (0.3 + 0.7 * scale)
    owned = (iou[:, :n] * strength).max(1)
    site = (
        (0.25 + 0.75 * agreement)
        * np.minimum(1, np.sqrt(area / 300))
        * (1 - 0.96 * owned)
    )
    proposals = primary.copy()
    for oid in weak:
        # Rescue a low-ranked label at an entirely new location first.
        represented = lab == oid
        near = iou[:, n:][:, lab[n:] == oid].max(1, initial=0.0)
        seen = [
            j
            for j, g in enumerate(members)
            if any(g["seg"] is z["seg"] and z["oid"] == oid for z in primary)
        ]
        if seen:
            near = np.maximum(near, iou[:, seen].max(1))
        # Two low-confidence original classifications and two unclassified sites.
        for category, count in ((True, 2), (False, 2)):
            rank = site * (0.5 + 0.5 * scale) if category else site
            allowed = (
                (area >= 64) & (area < 0.50 * h * w) & (represented[:n] == category)
            )
            for _ in range(count):
                ok = allowed & (near < 0.45)
                if not ok.any():
                    break
                j = int(np.where(ok, rank, -1.0).argmax())
                row = members[j]
                proposals.append(
                    dict(
                        row,
                        oid=oid,
                        original_oid=row["oid"],
                        role="tail" if category else "alternative",
                    )
                )
                near = np.maximum(near, iou[:, j])
    return proposals


def prepared(rows):
    return [
        dict(
            row,
            id=j,
            cluster=j,
            unified_prior=(
                0.5 + 0.5 * min(1.0, row["score"])
                if row["role"] == "winner"
                else 0.38 if row["role"] == "tail" else 0.25
            ),
        )
        for j, row in enumerate(rows)
    ]


def solve(db, dev, key, rows, pred, sources):
    from . import v11w_plus_post as p, v11polish as align
    from .v11f_roles_model import _local

    if not rows:
        return []
    fuse = _local(p.base.fuse, SOURCES=sources)
    finish = _local(p.base.finalize, fuse=fuse)
    post = _local(p.solve_frame, finish=finish)
    poses = post(db, key, rows, pred, dev)
    return align.refine(db.frame(*key), db, poses)[0]
