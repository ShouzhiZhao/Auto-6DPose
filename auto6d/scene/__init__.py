"""Auto-6DPose. Static-scene inference with explicit coordinate frames."""

from __future__ import annotations
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
from .. import inputs
from ..engine import validate, _normalize, select, _export
from ..schema import Observation
from .calibration import estimate


def load_scene(source, calibration="auto", recheck=True):
    """Load a scene without treating missing extrinsics as identity transforms."""
    if calibration not in ("auto", "provided", "estimate"):
        raise ValueError("calibration must be auto, provided or estimate")
    if isinstance(source, Observation):
        obs = source
        given = [not np.allclose(v.view_to_ref, np.eye(4)) for v in obs.views[1:]]
        if calibration == "provided":
            given = [True] * len(given)
    else:
        path = Path(source).resolve(strict=True)
        data = json.loads(path.read_bytes())
        items = data.get("views", [data])
        if not isinstance(items, list) or not items:
            raise ValueError("A scene needs at least one view")
        given = ["view_to_ref" in v for v in items[1:]]
        views = []
        for i, row in enumerate(items):
            scene = inputs.classic._id(
                row.get("scene_id", data.get("scene_id", 0)), "scene_id"
            )
            im = inputs.classic._id(
                row.get("image_id", data.get("image_id", 0)), "image_id"
            )
            item = dict(row)
            item.setdefault("view_to_ref", np.eye(4))
            views.append(inputs._view(path.parent, item, i, scene, im))
        wanted = {d.oid for v in views for d in v.detections}
        if recheck and wanted:
            if isinstance(data["models"], dict):
                wanted.update(map(int, data["models"]))
            else:
                directory = inputs.classic.catalog_guard.check(
                    path.parent / data["models"]
                )
                wanted.update(
                    map(int, json.loads((directory / "models_info.json").read_bytes()))
                )
        meshes, info = inputs.classic._models(path.parent, data, wanted)
        clock = [s for v in views for s in v.clock.values()]
        obs = Observation(
            views,
            {o: (m, info[str(o)]) for o, m in meshes.items()},
            sum(clock) if clock else None,
        )
    if not obs.views:
        raise ValueError("A scene needs at least one view")
    if calibration == "auto":
        calibration = "estimate" if given and not any(given) else "provided"
    if calibration == "provided" and not all(given):
        raise ValueError(
            "Incomplete extrinsics. Provide all transforms or choose calibration='estimate'"
        )
    if not np.allclose(obs.views[0].view_to_ref, np.eye(4)):
        raise ValueError("Scene must start in the reference camera")
    if len({v.frame_key[0] for v in obs.views}) > 1:
        raise ValueError("Use a separate predict_high_precision call for each scene_id")
    for v in obs.views:
        validate(Observation([replace(v, view_to_ref=np.eye(4))], obs.models))
    return replace(obs, views=[_normalize(v) for v in obs.views]), calibration


def _transform(p, matrix, indices):
    r = matrix[:3, :3]
    ev = p["evidence"]
    return dict(
        p,
        R=(r @ np.reshape(p["R"], (3, 3))).ravel().tolist(),
        t=(r @ p["t"] + matrix[:3, 3]).tolist(),
        evidence=dict(ev, indices=[[indices[i], j] for i, j in ev.get("indices", [])]),
    )


def _select(poses, models):
    converted = []
    for p in poses:
        if p["t"][2] <= 0:
            continue
        ev = p["evidence"]
        row = dict(
            oid=p["obj_id"],
            score=p["score"],
            R=p["R"],
            t=p["t"],
            instance=ev.get("instance"),
            indices=[tuple(k) for k in ev.get("indices", [])],
            pose=p,
        )
        _export(row)
        converted.append(row)
    return [item["pose"] for item in select(converted, models)]


def _component(engine, obs, frames, transforms, polish):
    from .rig import polish as refine

    indices = sorted(transforms)
    ref = indices[0]
    views = [replace(obs.views[i], view_to_ref=transforms[i]) for i in indices]
    candidates = []
    for i in indices:
        for pose in frames[i].get("scene_poses", frames[i]["poses"]):
            row = _transform(pose, transforms[i], [i])
            row["evidence"]["source_view"] = i
            if i != ref:
                row["score"] *= 0.60
            candidates.append(row)
    calls = 0
    # Every joint network request includes the component reference. Never
    # concatenate cameras that belong to different registration components.
    for start in range(1, len(indices), 7):
        window = [0, *range(start, min(start + 7, len(indices)))]
        sub = [views[j] for j in window]
        if not any(v.detections for v in sub):
            continue
        joint = engine.predict(Observation(sub, obs.models))
        calls += 1
        for p in joint["poses"]:
            if p["evidence"].get("origin") != "joint":
                continue
            candidates.append(_transform(p, np.eye(4), [indices[j] for j in window]))
    moved = 0
    if len(indices) > 1 and polish and candidates:
        candidates, moved = refine(
            views, obs.models, [p for p in candidates if p["t"][2] > 0]
        )
    poses = _select(candidates, obs.models)
    return dict(
        reference=ref,
        views=indices,
        poses=poses,
        score_order=list(range(len(poses))),
        joint_requests=calls,
        edge_updates=moved,
        transferred=sum(p["evidence"].get("source_view", ref) != ref for p in poses),
    )


def run(engine, scene, calibration, recheck, polish):
    from .identity import reconsider
    from .mono import enhance, catalog_prior

    start = time.perf_counter()
    obs, mode = load_scene(scene, calibration, recheck)
    frames = []
    prior = (
        catalog_prior(obs.models)
        if any(v.depth is None for v in obs.views)
        else ({}, 0.0, 0.0)
    )
    cache = {}
    for i, v in enumerate(obs.views):
        local = replace(v, view_to_ref=np.eye(4))
        raw = engine.predict(Observation([local], obs.models))
        changes = []
        attempts = 0
        if recheck:
            local, changes, attempts = reconsider(engine, local, obs.models, raw, cache)
            if changes:
                raw = engine.predict(Observation([local], obs.models))
                obs.views[i] = replace(local, view_to_ref=v.view_to_ref)
        rows, stats = enhance(
            local,
            obs.models,
            raw["poses"],
            engine.device,
            raw["trace"].get("refinement", {}),
            prior,
        )
        raw["trace"].update(
            identity_checks=attempts, identity_changes=changes, photo=stats
        )
        frames.append(
            dict(
                view=i,
                poses=rows,
                score_order=sorted(range(len(rows)), key=lambda k: -rows[k]["score"]),
                trace=raw["trace"],
            )
        )
    cache.clear()
    if mode == "provided":
        groups = [{i: v.view_to_ref for i, v in enumerate(obs.views)}]
    else:
        groups = estimate(frames, obs.models)
    covered = {i for group in groups for i in group}
    fallback = sorted(set(range(len(frames))) - covered)
    groups.extend({i: np.eye(4)} for i in fallback)
    groups.sort(key=min)
    components = []
    from .multiview import refine_component
    from .transfer import recover

    for group in groups:
        stats = (
            refine_component(obs, frames, group, engine.device, mode == "estimate")
            if polish
            else {}
        )
        group[min(group)] = np.eye(4)
        if stats.get("merged_views"):
            stats["recovered"] = recover(group, frames, obs.models)
        for i, m in group.items():
            frames[i].update(reference=min(group), view_to_ref=m.tolist())
        components.append(
            dict(_component(engine, obs, frames, group, polish), rgb_bundle=stats)
        )
    first = components[0]
    return dict(
        method="Auto-6DPose",
        mode="high_precision",
        step=engine.net.provenance["step"],
        camera="first",
        translation_unit="mm",
        rotation_order="row-major",
        poses=first["poses"],
        score_order=first["score_order"],
        frames=frames,
        components=components,
        seconds=time.perf_counter() - start,
        upstream_seconds=obs.detector_seconds,
        trace=dict(
            calibration=mode,
            unregistered=fallback,
            components=len(components),
            cameras=len(frames),
            identity_checks=sum(f["trace"]["identity_checks"] for f in frames),
        ),
    )
