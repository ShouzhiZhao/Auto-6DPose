"""Read a single observation. The dataset and directory layout are not policy inputs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from tools import v11xtra_pipeline as classic
from tools.v11_state import require
from .schema import Detection, Observation, View


def extrinsic(value):
    t = np.asarray(value, dtype=np.float64).reshape(4, 4)
    r = t[:3, :3]
    require(
        np.isfinite(t).all()
        and np.allclose(t[3], [0, 0, 0, 1], atol=1e-7)
        and np.allclose(r.T @ r, np.eye(3), atol=1e-4)
        and abs(np.linalg.det(r) - 1) < 1e-4,
        "view_to_ref must be a rigid transform, translation in mm",
    )
    return t


def _rgb(image):
    if image.ndim == 2:
        if image.dtype == np.uint16:
            white = max(1, float(np.percentile(image[::4, ::4], 99.9)))
            image = cv2.convertScaleAbs(image, alpha=255 / white)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    require(
        image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8,
        "Expected an 8-bit color or 8/16-bit grayscale image",
    )
    return image


def depth_mm(raw, scale, shape):
    require(
        raw.shape == shape and raw.dtype.kind in ("u", "f"),
        "Depth must be aligned optical Z",
    )
    z = raw.astype("f") * classic._positive(scale, "depth_scale")
    valid = np.isfinite(z) & (z > 0) & (raw != 65535)
    return np.where(valid, z, 0).astype("f") if valid.any() else None


def _mask(base, row, shape):
    require(("mask" in row) != ("segmentation" in row), "Provide a mask file or RLE")
    if "segmentation" in row:
        seg = row["segmentation"]
        require(
            tuple(seg["size"]) == shape
            and isinstance(seg["counts"], list)
            and all(type(v) is int and v >= 0 for v in seg["counts"])
            and sum(seg["counts"]) == shape[0] * shape[1],
            "Invalid uncompressed COCO RLE",
        )
        return classic._mask(seg).astype(bool)
    path = classic._file(base, row["mask"])
    labels = classic._image(path, cv2.IMREAD_UNCHANGED)
    require(
        labels.shape == shape,
        "Expected single-channel mask in native image coordinates",
    )
    if "mask_id" in row:
        return labels == classic._id(row["mask_id"], "mask_id", 1)
    require(len(np.unique(labels[labels != 0])) <= 1, "Instance image requires mask_id")
    return labels != 0


def _read_records(base, records):
    records = (
        json.loads((base / records).read_bytes())
        if isinstance(records, str)
        else records
    )
    require(isinstance(records, list), "Detector records must be a list")
    return records


def _streams(base, mapping, scene, image):
    require(
        isinstance(mapping, dict), "streams must map source names to detection lists"
    )
    return {
        name: [
            r
            for r in _read_records(base, values)
            if (r.get("scene_id", scene), r.get("image_id", image)) == (scene, image)
        ]
        for name, values in mapping.items()
    }


def _view(base, row, index, scene, image):
    pose = extrinsic(
        row.get("view_to_ref", np.eye(4)) if not index else row["view_to_ref"]
    )
    require(index or np.allclose(pose, np.eye(4)), "First view must be the reference")
    rgb = _rgb(classic._image(classic._file(base, row["rgb"]), cv2.IMREAD_UNCHANGED))
    K = classic._intrinsics(row["K"])
    shape = rgb.shape[:2]
    z = None
    if row.get("depth") is not None:
        raw = classic._image(classic._file(base, row["depth"]), cv2.IMREAD_UNCHANGED)
        z = depth_mm(raw, row["depth_scale"], shape)
    v = View(rgb, K, pose, z, [])
    require(
        sum(k in row for k in ("detections", "mask", "streams")) <= 1,
        "Choose just one source of 2D prompts for each view",
    )
    sources = {}
    clocks = {}
    if "streams" in row:
        sources = _streams(base, row["streams"], scene, image)
        proposals = []
        for name, entries in sources.items():
            times = {float(r["time"]) for r in entries if "time" in r}
            require(
                len(times) <= 1 and all(np.isfinite(t) and t >= 0 for t in times),
                "Invalid detector timing",
            )
            if times:
                clocks[name] = times.pop()
            proposals.extend(dict(r, source=name) for r in entries)
    elif "mask" in row:
        proposals = [row]
    else:
        proposals = _read_records(base, row.get("detections", []))
    for rec in proposals:
        if (rec.get("scene_id", scene), rec.get("image_id", image)) != (scene, image):
            continue
        if "category_id" in rec and "obj_id" in rec:
            require(
                rec["category_id"] == rec["obj_id"], "Conflicting object identifiers"
            )
        oid = classic._id(rec.get("obj_id", rec.get("category_id")), "obj_id")
        m = _mask(base, rec, shape)
        if not m.any() and sources:
            continue
        require(m.any(), "Empty instance mask")
        score = float(rec.get("score", 1.0))
        source = rec.get("source", "provided")
        instance = rec.get("instance")
        require(
            np.isfinite(score) and score >= 0 and isinstance(source, str) and source,
            "Invalid detection",
        )
        require(
            instance is None or (isinstance(instance, str) and instance),
            "Expected a nonempty instance string",
        )
        v.detections.append(Detection(oid, m, score, source, instance))
    v.frame_key = (scene, image)
    v.clock = clocks
    return v


def depth_supported(view, detection):
    if view.depth is None:
        return False
    values = view.depth[detection.mask]
    return np.count_nonzero(values > 20) >= max(8, 0.01 * len(values))


def ensemble(v, models, canonical=False):
    """Use evidence only. Timings are optional bookkeeping, never selection inputs."""
    names = {d.source for d in v.detections}
    if not set(classic.champ.rescue.FIVE) <= names <= set(classic.champ.rescue.SEVEN):
        return None, {}
    if not any(depth_supported(v, r) for r in v.detections):
        return None, {}
    if any(r.instance is not None for r in v.detections):
        return None, {}
    # Opaque IDs. Compact in stable source/first-occurrence order so even ties in the
    # legacy weak-class budget do not depend on numerical CAD labels.
    scene, image = v.frame_key
    actual = {}
    labels = {}
    for source in classic.champ.rescue.SEVEN:
        if source not in names:
            continue
        records = []
        for r in v.detections:
            if r.source != source:
                continue
            oid = labels.setdefault(r.oid, len(labels) + 1 if canonical else r.oid)
            records.append(
                dict(
                    scene_id=scene,
                    image_id=image,
                    category_id=oid,
                    segmentation=classic._rle(r.mask),
                    score=r.score,
                    time=v.clock.get(source, 0.0),
                )
            )
        actual[source] = records
    raw = []
    rows, prompts, times, count = classic._five(
        actual, scene, image, v.depth.shape, raw
    )
    selected = {r["oid"] for r in rows}
    bank = {n: models[o] for o, n in labels.items()}
    frame = classic.Frame(
        scene,
        image,
        v.rgb,
        v.depth,
        1.0,
        v.K,
        {o: bank[o][0] for o in selected},
        {str(o): bank[o][1] for o in selected},
        rows,
        prompts,
        "five_sources",
        times,
        count,
        raw,
        catalog={str(o): meta for o, (_, meta) in bank.items()},
        prepared_cads=bank,
    )
    return frame, {n: o for o, n in labels.items()}


def load(path):
    path = Path(path).resolve(strict=True)
    base = path.parent
    data = json.loads(path.read_bytes())
    items = data.get("views", [data])
    require(
        isinstance(items, list) and 1 <= len(items) <= 8,
        "Expected between one and eight views",
    )
    views = []
    total = 0.0
    timed = False
    for idx, row in enumerate(items):
        s = classic._id(row.get("scene_id", data.get("scene_id", 0)), "scene_id")
        i = classic._id(row.get("image_id", data.get("image_id", 0)), "image_id")
        view = _view(base, row, idx, s, i)
        views.append(view)
        timed |= bool(view.clock)
        total += sum(view.clock.values())
    active = {r.oid for v in views for r in v.detections}
    meshes, info = classic._models(base, data, active)
    models = {o: (meshes[o], info[str(o)]) for o in sorted(active)}
    return Observation(views, models, total if timed else None)
