"""Optional five- or seven-source recovery and alignment for one RGB-D frame."""

from dataclasses import replace

import numpy as np
import torch

from . import residual_search as search, quarter_rotation as quarter, rotation_fusion as merger
from .validation import require

STAGES = ("winner", "tail", "alternative")
PROTECT = ("off", *STAGES)
DIRECT = ("off", "depth", "appearance")


def sources(names):
    names = set(names)
    for group in (search.FIVE, search.SEVEN):
        if names == set(group):
            return group
    raise ValueError(
        "Provide spot, sam6d, cnos, muse and nids, optionally with both noctis and clon"
    )


def plan(frame, base, mode):
    """Freeze the choice of sites and weak classes using the original roll result."""
    require(mode in PROTECT, "Unknown recovery stage")
    if mode == "off" or frame.mode == "known_mask":
        return []
    raw = frame.source_rows
    require(raw, "Need the original streams for recovery")
    names = sources(g["src"] for g in raw)
    models = sorted(
        map(int, frame.catalog if frame.catalog is not None else frame.info)
    )
    require(
        models and len(set(models)) == len(models) and models[0] >= 0,
        "Invalid CAD catalog",
    )
    if mode == "winner":
        best = search.catalog(raw)
        ids = search.novel(best, frame.rows, sources=names, limit=12)
        return [dict(best[i], role="winner") for i in ids]
    offers = search.offers(raw, frame.rows, base, models, names)
    return [g for g in offers if g["role"] in STAGES[: PROTECT.index(mode)]]


def _requests(offers):
    # The network observes the mask and requested CAD only. Preserve source,
    # order and confidence for each role when verifying its hypotheses.
    seen, unique, indices = {}, [], []
    for row in offers:
        key = row["oid"], tuple(row["seg"]["counts"])
        if key not in seen:
            seen[key] = len(unique)
            unique.append(row)
        indices.append(seen[key])
    return search.prepared(unique), indices


def _ensure_meshes(app, frame, rows):
    missing = {r["oid"] for r in rows} - frame.meshes.keys()
    if missing:
        require(frame.catalog is not None, "Missing CAD catalog")
        if frame.prepared_cads is not None:
            meshes={o:frame.prepared_cads[o][0] for o in missing}
            info={str(o):frame.prepared_cads[o][1] for o in missing}
        else:
            meshes, info = app._models(frame.model_root, {"models": frame.catalog}, missing)
        # The observation and the bank share the same dictionaries.
        frame.meshes.update(meshes)
        frame.info.update(info)


def _recover(app, net, frame, db, dev, poses, offers, stats):
    rows, index = _requests(offers)
    require(len(offers) <= 28, "Unexpected protection budget")
    _ensure_meshes(app, frame, rows)
    key = frame.scene, frame.image
    xs = list(app.requests(replace(frame, rows=rows), dev, cache=db.input_cads))
    main, _ = app._infer_part(net, frame, dev, db, rows, xs=xs)
    extra = quarter.packet(net, xs)
    stats["requests"] = len(rows)
    stats["prompts"] = [
        dict(
            role=g["role"],
            request=j,
            obj_id=g["oid"],
            original_obj_id=g.get("original_oid", g["oid"]),
            source=g["src"],
            source_index=g["source_index"],
            score=g["score"],
        )
        for g, j in zip(offers, index, strict=True)
    ]
    for role in STAGES:
        positions = [i for i, g in enumerate(offers) if g["role"] == role]
        if not positions:
            continue
        ids = [index[i] for i in positions]
        mini = search.prepared([offers[i] for i in positions])

        def solve(raw):
            return search.solve(
                db,
                dev,
                key,
                mini,
                {k: v[ids] for k, v in raw.items()},
                stats["sources"],
            )

        group, rolls = merger.fuse(solve(main), solve(extra), db)
        poses, merged = merger.fuse(poses, group, db)
        stats["stages"][role] = dict(requests=len(ids), rolls=rolls, fusion=merged)
    return poses


@torch.inference_mode()
def finish(app, net, frame, db, dev, poses, roll3, protect, direct, consensus=False):
    """Original result first, cumulative recovery second, optional alignment last."""
    require(protect in PROTECT and direct in DIRECT, "Invalid inference options")
    if frame.mode == "known_mask":
        protect = "off"
        consensus = False
    if protect == direct == "off" and not consensus:
        return poses, roll3
    stats = dict(
        protect=protect,
        direct=direct,
        requests=0,
        stages={},
        prompts=[],
        accepted=0,
        sources=(
            sources(frame.detector_seconds) if protect != "off" or consensus else ()
        ),
    )
    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        offers = plan(frame, poses, protect)
        if offers:
            poses = _recover(app, net, frame, db, dev, poses, offers, stats)
        if consensus:
            from . import pose_consensus

            require(frame.source_rows, "Need raw proposals for consensus")
            _ensure_meshes(app, frame, frame.source_rows)
            poses, stats["consensus"] = pose_consensus.run(
                net, frame, db, dev, poses, frame.source_rows, stats["sources"]
            )
        if direct != "off" and poses:
            from .direct_alignment import align

            poses, stats["accepted"] = align(
                db.frame(frame.scene, frame.image),
                db,
                poses,
                appearance=direct == "appearance",
            )
    for p in poses:
        require(
            (p["scene_id"], p["im_id"]) == (frame.scene, frame.image)
            and p["obj_id"] in frame.meshes
            and len(p["R"]) == 9
            and len(p["t"]) == 3
            and np.isfinite([*p["R"], *p["t"]]).all()
            and p["t"][2] > 0
            and 0 <= p["score"] <= 1,
            "Invalid protected pose",
        )
    stats["total"] = len(poses)
    return poses, dict(roll3, finish=stats)
