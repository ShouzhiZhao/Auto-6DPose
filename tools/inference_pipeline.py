"""Shared CAD, observation and RGB-D proposal operations for the SDK."""

from __future__ import annotations

import sys
from . import frame_inference
import io
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from . import mask_coverage as coverage, coverage_fusion as coverage_fuse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from . import observation_data as adapter, gpu_packet as forward
from . import cad_assets as assets, mask_selection as primary
from . import mask_expansion as selection, proposal_fusion as post
from .crop_size import DEFAULT_CROP_SIZE
from .validation import require
from . import quarter_rotation
from . import crop_rotations as orbit, cad_catalog as catalog_guard
from .surface_roles import _local


@dataclass
class Frame:
    scene: int
    image: int
    rgb: np.ndarray
    depth: np.ndarray
    depth_scale: float
    K: np.ndarray
    meshes: dict
    info: dict
    rows: list
    prompts: list
    mode: str
    detector_seconds: dict
    base_count: int
    source_rows: list | None = None
    model_root: Path | None = None
    catalog: dict | None = None
    prepared_cads: dict | None = None
    crop_size: int = DEFAULT_CROP_SIZE


def _file(base, name):
    require(isinstance(name, str) and name, "Expected a local file path")
    path = base / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _image(path, flag):
    image = cv2.imread(str(path), flag)
    require(image is not None, f"Cannot decode {path}")
    return image


def _positive(value, label):
    require(
        type(value) in (float, int) and math.isfinite(value) and value > 0,
        f"{label} must be finite and positive",
    )
    return float(value)


def _id(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid {label}")
    return value


def _intrinsics(values):
    K = np.asarray(values, dtype="f")
    require(K.shape in ((3, 3), (9,)), "K must be 3 by 3")
    K = K.reshape(3, 3)
    require(
        np.isfinite(K).all()
        and K[0, 0] > 0
        and K[1, 1] > 0
        and np.allclose(K[2], [0, 0, 1])
        and abs(float(np.linalg.det(K))) > 1.0e-6,
        "Invalid camera intrinsics",
    )
    return K


def _rle(mask):
    require(
        mask.ndim == 2 and np.isfinite(mask).all() and mask.any(),
        "Need a nonempty single-channel mask",
    )
    pixels = (mask != 0).reshape(-1, order="F")
    cuts = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.r_[0, cuts, len(pixels)]).tolist()
    if pixels[0]:
        counts.insert(0, 0)
    return dict(size=list(mask.shape), counts=counts)


def _mask(seg):
    return (
        np.repeat((np.arange(len(seg["counts"])) % 2).astype("u1"), seg["counts"])
        .reshape(seg["size"], order="F")
        .copy()
    )


def _five(streams, scene, image, shape, source_rows=None):
    """Validate the five raw sources, retaining source indices for the selected prompts."""
    require(isinstance(streams, dict), "Expected a detector map")
    names = frame_inference.sources(streams)
    supplemental = {}
    selected = {}
    indices = defaultdict(list)
    for name in names:
        records = streams[name]
        require(isinstance(records, list), f"{name} must be a detection array")
        plate = []
        nonempty = False
        for j, rec in enumerate(records):
            require(isinstance(rec, dict), f"Invalid {name} record {j}")
            if (rec["scene_id"], rec["image_id"]) != (scene, image):
                continue
            _id(rec["scene_id"], "scene_id")
            _id(rec["image_id"], "image_id")
            _id(rec["category_id"], "category_id")
            require(math.isfinite(rec["time"]) and rec["time"] >= 0, "Invalid detector time")
            seg = rec["segmentation"]
            runs = seg["counts"]
            require(
                seg["size"] == list(shape)
                and all(type(n) is int for n in seg["size"])
                and isinstance(runs, list)
                and runs
                and all(type(v) is int and v >= 0 for v in runs)
                and sum(runs) == math.prod(shape),
                f"Invalid uncompressed COCO RLE in {name} record {j}",
            )
            item = primary._adapt(rec, name)
            if item is not None:
                if source_rows is not None:
                    source_rows.append(dict(item, source_index=j))
                if name in selection.NAMES:
                    indices[selection._key(item)].append(j)
                nonempty = True
            # Match the selector's timing check before empty masks are discarded.
            plate.append(rec)
        if not plate and name not in selection.NAMES:
            continue
        require(nonempty, f"Missing nonempty {name} detections for one frame")
        if name in selection.NAMES:
            selected[name] = plate
        else:
            supplemental[name] = primary._seconds(plate)
    first, clock = primary.frame({name: selected[name] for name in primary.NAMES})
    prefix = [dict(r, id=i) for i, r in enumerate(first)]
    rows, _, clock = selection.frame(selected, prefix, clock)
    count = len(rows)
    for j, r in enumerate(rows):
        r["id"] = j
    more = coverage.extend(selected, rows)
    require(len(more) <= coverage.LIMIT, "Extra proposal budget exceeded")
    rows = rows + more
    prompts = []
    for j, r in enumerate(rows):
        require(r["id"] == j and (r["scene"], r["image"]) == (scene, image),
                "Coverage proposal order or camera mismatch")
        require(selection._key(r) in indices, "Expected original detector mask")
        prompts.append(
            dict(
                id=j,
                obj_id=r["oid"],
                source=r["src"],
                source_indices=indices[selection._key(r)],
                cluster=r["cluster"],
                score=r["score"],
                unified_prior=r["unified_prior"],
            )
        )
        if j >= count:
            prompts[-1]["coverage"] = True
    return rows, prompts, {**clock["sources"], **supplemental}, count


def _diameter(vertices):
    # Use the convex hull to omit interior vertices, with bounded working
    # storage. Supplying the measured diameter avoids this quadratic fallback.
    vertices = np.unique(np.asarray(vertices, dtype=np.float64), axis=0)
    if len(vertices) > 3:
        dims = np.linalg.matrix_rank(vertices - vertices[0])
        if dims == 3:
            vertices = vertices[ConvexHull(vertices).vertices]
    require(len(vertices) <= 24000, "Supply diameter in millimetres for a large CAD")
    return max(
        float(cdist(vertices[i : i + 128], vertices).max())
        for i in range(0, len(vertices), 128)
    )


def _symmetry(info):
    for v in info.get("symmetries_discrete", ()):
        M = np.asarray(v, dtype=float).reshape(4, 4)
        R = M[:3, :3]
        require(
            np.isfinite(M).all()
            and np.allclose(M[-1], [0, 0, 0, 1])
            and np.allclose(R.T @ R, np.eye(3), atol=1e-3)
            and abs(np.linalg.det(R) - 1) < 1e-3,
            "Invalid rigid symmetry",
        )
    for c in info.get("symmetries_continuous", ()):
        axis, offset = (np.asarray(c[k], dtype=float) for k in ("axis", "offset"))
        require(
            axis.shape == offset.shape == (3,)
            and np.isfinite([axis, offset]).all()
            and abs(np.linalg.norm(axis) - 1.0) < 1e-3,
            "Invalid continuous symmetry",
        )


def load_cad(path, meta, scale=1.0):
    """Return prepared geometry and metadata in the original CAD coordinate frame, in mm."""
    scale = _positive(scale, "mesh_scale_mm")
    mesh = trimesh.load(catalog_guard.check(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        require(
            len(mesh.graph.nodes_geometry) == 1,
            "Export one mesh in the desired CAD coordinate frame",
        )
        # Retain local metric units explicitly. No automatic conversion by file format.
        mesh = mesh.to_geometry()
    require(
        isinstance(mesh, trimesh.Trimesh)
        and len(mesh.faces) > 0
        and len(mesh.vertices) > 0
        and np.isfinite(mesh.vertices).all()
        and np.isfinite(mesh.area)
        and mesh.area > 0,
        f"Expected a finite triangle mesh in {path}",
    )
    if scale != 1.0:
        mesh.apply_scale(scale)
    info = dict(meta)
    _symmetry(info)
    if "diameter" not in info:
        info["diameter"] = _diameter(mesh.vertices)
    d = _positive(info["diameter"], "diameter")
    span = float(mesh.extents.max())
    require(
        span <= 1.02 * d and d <= 1.02 * float(np.linalg.norm(mesh.extents)),
        "Mesh and metadata disagree. Check mesh_scale_mm and diameter in mm.",
    )
    return mesh, info


def _models(base, cfg, wanted, registry=None):
    catalog = cfg["models"]
    if isinstance(catalog, str):
        folder = catalog_guard.check(base / catalog)
        require(folder.is_dir(), "Expected a models directory")
        metadata = json.loads(catalog_guard.check(folder / "models_info.json").read_bytes())
        catalog = {
            str(k): dict(mesh=str(folder / f"obj_{k:06d}.ply"), **metadata[str(k)])
            for k in map(int, metadata)
        }
    require(isinstance(catalog, dict), "Expected models keyed by object ID")
    if registry is not None:
        registry.update(catalog)
    meshes, info = {}, {}
    for k in sorted(wanted):
        require(str(k) in catalog, f"Missing model for object {k}")
        rec = dict(catalog[str(k)])
        path = _file(base, rec.pop("mesh"))
        scale = rec.pop("mesh_scale_mm", 1.0)
        meshes[k], info[str(k)] = load_cad(path, rec, scale)
    return meshes, info


class Inputs:
    """Adapter for a caller-provided RGB-D observation and its CADs."""

    def __init__(self, frame, dev):
        self.observation = frame
        self.dev = torch.device(dev)
        self.info = frame.info
        self.cads = {}

    def frame(self, scene, image):
        frame = self.observation
        require((scene, image) == (frame.scene, frame.image), "Frame changed")
        c = (
            torch.as_tensor(frame.rgb, device=self.dev).permute(2, 0, 1)[None].float()
            / 255
        )
        z = torch.as_tensor(frame.depth, device=self.dev)
        depth = torch.where(z == 65535, 0.0, z)[None, None] * frame.depth_scale
        K = z.new_tensor(frame.K).reshape(3, 3)
        return c, depth, K

    def cad(self, oid):
        if oid not in self.cads:
            self.cads[oid] = assets.prepare(
                self.observation.meshes[oid], self.info[str(oid)], self.dev
            )
        return self.cads[oid]


def requests(frame, dev, *, cache=None):
    """Stream RGB-D crops for five-source inference at the configured resolution."""
    bank = {} if cache is None else cache
    mm = frame.depth * frame.depth_scale
    mm[frame.depth == 65535] = 0
    for r in frame.rows:
        k = r["oid"]
        if k not in bank:
            bank[k] = adapter.cad_entry(frame.meshes[k], frame.info[str(k)], dev)
        yield adapter.request(
            frame.rgb, _mask(r["seg"]), mm * 0.001, frame.K, bank[k], dev, True,
            crop_size=frame.crop_size,
        )


def _cuda(dev):
    dev = torch.device(dev)
    require(
        dev.type == "cuda" and torch.cuda.is_available(), "A CUDA device is required"
    )
    require(
        torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cudnn.allow_tf32,
        "Use configure_device() before loading the model",
    )
    return dev


def configure_device(device):
    dev = torch.device(device)
    require(
        dev.type == "cuda" and torch.cuda.is_available(), "A CUDA device is required"
    )
    torch.cuda.set_device(
        dev.index if dev.index is not None else torch.cuda.current_device()
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    return _cuda(torch.device("cuda", torch.cuda.current_device()))


def _bank(frame, dev, bank):
    if bank is None:
        bank = orbit.Surfaces(Inputs(frame, dev))
    require(bank.inner.observation is frame and bank.inner.dev == dev,
            "Use the CADs and camera from this frame")
    if not hasattr(bank, "input_cads"):
        bank.input_cads = {}
    return bank


@torch.inference_mode()
def _infer_part(net, frame, dev, bank, rows, *, xs=None):
    """Run each prompt at 0 and 180 degrees. Merge in the physical camera frame."""
    dev = _cuda(dev)
    require(not net.training, "Load the model in eval mode")
    db = _bank(frame, dev, bank)

    def predict(xs, rolled):
        ys = []
        for request in xs:
            prediction = net(orbit.half_turn(request) if rolled else request)
            ys.append({k: prediction[k] for k in forward.FIELDS.values()})
        with np.load(io.BytesIO(forward.packet(ys, rows[0]["id"])), allow_pickle=False) as f:
            return dict(f)

    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        if xs is None:
            xs = list(requests(replace(frame, rows=rows), dev, cache=db.input_cads))
        primary = predict(xs, False)
        frame_inference.remember(frame, db, net, rows, primary)
        flipped = predict(xs, True)
        combined, stats = orbit.combine(primary, flipped, rows, db, dev)
        return combined, stats


@torch.inference_mode()
def _refine_part(frame, predictions, dev, bank, rows):
    """Reuse the frozen five-source postprocessor with local sensor and CAD access."""
    dev = _cuda(dev)
    # Bind the asset accessor in a private function namespace. The proposal
    # search, geometric verifier and frame fusion use their original modules.
    from . import pose_alignment
    bank = _bank(frame, dev, bank)
    local = _local(post.refine.__wrapped__,
                   base=SimpleNamespace(open_inputs=lambda *_: bank))
    poses = local(frame, rows, predictions, dev)
    refined, stats = pose_alignment.refine(bank.frame(frame.scene, frame.image), bank, poses)
    return refined, stats

def _parts(frame):
    cut = frame.base_count
    n = len(frame.rows)
    require(0 < cut <= min(selection.LIMIT, n) and n - cut <= coverage.LIMIT
            and [r["id"] for r in frame.rows] == list(range(n)),
            "Invalid mask partition")
    return [slice(0, cut)] + ([slice(cut, n)] if n > cut else [])


def _join(packets):
    if len(packets) == 1:
        return packets[0]
    return {k: np.concatenate([v[k] for v in packets], axis=0) for k in packets[0]}


def _counts(records):
    return {k: sum(v[k] for v in records) for k in records[0]}


def _fuse(frame, groups, db):
    if len(groups) == 1:
        return groups[0], None
    poses, stats = coverage_fuse.fuse(groups[0], groups[1], db)
    return poses, dict(stats, base_requests=frame.base_count,
                       extra_requests=len(frame.rows) - frame.base_count)



@torch.inference_mode()
def _orthogonal(net, frame, db, dev, poses):
    """Run one more forward per prompt after both groups are verified and fused."""
    require(not net.training, "Load the model in eval mode")
    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        xs = list(requests(frame, dev, cache=db.input_cads))
        final, stats = quarter_rotation.solve(net, xs, frame.rows, db, dev, poses)
    allowed = {r["oid"] for r in frame.rows}
    require(stats["total"] == len(final)
            and stats["orthogonal_requests"] == len(frame.rows),
            "Invalid third-roll statistics")
    for p in final:
        require((p["scene_id"], p["im_id"]) == (frame.scene, frame.image)
                and p["obj_id"] in allowed and len(p["R"]) == 9 and len(p["t"]) == 3
                and np.isfinite([*p["R"], *p["t"]]).all() and p["t"][2] > 0
                and 0 <= p["score"] <= 1, "Invalid third-roll pose")
    return final, stats


@torch.inference_mode()
def run_frame(net, frame, dev, *, with_roll3=False, protect="off", direct="off", consensus=False, stack="off", ownership=False, orphans=False, flip="off"):
    """Finish the primary poses before processing any supplementary mask."""
    dev = _cuda(dev)
    torch.cuda.synchronize(dev)
    start = time.perf_counter()
    db = _bank(frame, dev, None)
    outputs, groups, rolls, alignment = [], [], [], []
    before, forward_s = start, 0.0
    for part in _parts(frame):
        rows = frame.rows[part]
        raw, roll = _infer_part(net, frame, dev, db, rows)
        torch.cuda.synchronize(dev)
        forward_s += time.perf_counter() - before
        poses, stats = _refine_part(frame, raw, dev, db, rows)
        outputs.append(raw)
        groups.append(poses)
        rolls.append(roll)
        alignment.append(stats)
        torch.cuda.synchronize(dev)
        before = time.perf_counter()
    poses, extra = _fuse(frame, groups, db)
    raw = _join(outputs)
    torch.cuda.synchronize(dev)
    ready = time.perf_counter()
    final, roll3 = _orthogonal(net, frame, db, dev, poses)
    torch.cuda.synchronize(dev)
    timing = dict(network_and_inputs=forward_s, post=ready-start-forward_s,
                  roll3=time.perf_counter()-ready)
    final, roll3 = frame_inference.finish(
        sys.modules[__name__], net, frame, db, dev, final, roll3, protect, direct, consensus,
        stack=stack, ownership=ownership, orphans=orphans, flip=flip,
    )
    if "finish" in roll3:
        torch.cuda.synchronize(dev)
        timing["finish"] = time.perf_counter() - ready - timing["roll3"]
    result = final, raw, _counts(rolls), _counts(alignment), extra, timing
    return (*result, roll3) if with_roll3 else result
