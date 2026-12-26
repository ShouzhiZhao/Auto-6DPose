"""Auto-6DPose. Static-scene inference with explicit coordinate frames."""

from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from .. import inputs
from ..engine import validate, _normalize
from ..schema import Observation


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
            scene = inputs.classic._id(row.get("scene_id", data.get("scene_id", 0)), "scene_id")
            im = inputs.classic._id(row.get("image_id", data.get("image_id", 0)), "image_id")
            item = dict(row)
            item.setdefault("view_to_ref", np.eye(4))
            views.append(inputs._view(path.parent, item, i, scene, im, precise_camera=True))
        wanted = {d.oid for v in views for d in v.detections}
        if recheck and wanted:
            if isinstance(data["models"], dict):
                wanted.update(map(int, data["models"]))
            else:
                directory = inputs.classic.catalog_guard.check(path.parent / data["models"])
                wanted.update(map(int, json.loads((directory / "models_info.json").read_bytes())))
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
        raise ValueError("Use a separate predict call for each scene_id")
    for v in obs.views:
        validate(Observation([replace(v, view_to_ref=np.eye(4))], obs.models))
    # The model uses float32 crops. Scene projection uses the original intrinsics.
    views = [
        replace(_normalize(v), K=np.asarray(v.K, dtype=np.float64).reshape(3, 3)) for v in obs.views
    ]
    return replace(obs, views=views), calibration
