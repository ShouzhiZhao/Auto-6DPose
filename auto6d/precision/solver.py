"""Dispatch by sensor evidence and calibration. No benchmark data or task inventory."""

from collections import defaultdict
from dataclasses import replace
import time

import numpy as np
import torch

from auto6d.schema import Observation
from auto6d.engine import _export, validate
from auto6d.scene import load_scene
from tools.crop_size import validate_crop_size
from tools.validation import require
from .depth import RGBD
from .multiview import calibrate


def order(rows):
    return sorted(range(len(rows)), key=lambda j: -rows[j]["score"])


def table(poses):
    """Preserve the native proposal order, including low-score alternatives."""
    return [(int(p["obj_id"]), float(p["score"]), list(p["R"]), list(p["t"])) for p in poses]


def _metadata(models):
    # A public SDK mesh can carry only a diameter and optional symmetries.
    catalog = {}
    for oid, (mesh, meta) in models.items():
        info = dict(meta)
        if not all(k + a in info for a in "xyz" for k in ("min_", "size_")):
            for a, x, span in zip("xyz", mesh.bounds[0], mesh.extents):
                info.setdefault("min_" + a, float(x))
                info.setdefault("size_" + a, float(span))
        catalog[oid] = (mesh, info)
    return catalog


def _check(engine):
    require(
        not engine.net.training
        and torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cudnn.allow_tf32,
        "Standard requires eval mode and strict FP32",
    )


class PrecisionSolver:
    """Reusable per-catalog session. Per-image results can be fused later, without another first pass."""

    def __init__(
        self,
        engine,
        models,
        *,
        crop_size=None,
        recheck=True,
        polish=True,
        rgb_weights=None,
        require_da3=False
    ):
        self.engine = engine
        self.models = _metadata(models)
        self.crop_size = validate_crop_size(engine.crop_size if crop_size is None else crop_size)
        self.recheck = recheck
        self.polish = polish
        self.rgb_weights = rgb_weights
        self.require_da3 = require_da3
        self.depth = RGBD(engine, crop_size=self.crop_size)
        self.color = None
        self.last_trace = {}
        self.last_stack = None

    def _solve(self, view):
        if view.depth is None or not (view.depth > 0).any():
            from .color import RGB
            from .prompts import prompts

            if self.color is None:
                self.color = RGB(
                    self.engine,
                    self.models,
                    self.rgb_weights,
                    crop_size=self.crop_size,
                    recheck=self.recheck,
                    polish=self.polish,
                    require_da3=self.require_da3,
                )
            solver = self.color
            view = replace(view, depth=None)
            view = replace(view, detections=prompts(view))
            kernel = "rgb"
        else:
            solver = self.depth
            kernel = "rgbd"
        out, base = solver.solve(Observation([view], self.models))
        detail = dict(solver.last_trace, kernel=kernel)
        return out, base, detail

    @torch.inference_mode()
    def frame(self, view):
        """Compute one camera's final and initial candidates, plus its diagnostics."""
        engine = self.engine
        _check(engine)
        local = replace(view, view_to_ref=np.eye(4))
        validate(Observation([local], self.models))
        details = dict(
            crop_size=self.crop_size,
            cameras=1,
            masks=[len(view.detections)],
            depth_cameras=int(view.depth is not None and view.depth.any()),
            identity_checks=0,
            identity_changes=[],
            kernel="empty",
        )
        # Named instances are hard constraints. Never let two distinct copies
        # suppress each other, or assign a new CAD to a named instance.
        groups = defaultdict(list)
        for j, d in enumerate(local.detections):
            groups[d.instance, d.oid if not self.recheck else None].append(j)
        final, base = [], []
        parts = []
        with engine._lock, torch.cuda.device(engine.device), torch.autocast("cuda", enabled=False):
            for (label, _), indexes in groups.items():
                dets = [local.detections[j] for j in indexes]
                if label is not None:
                    require(
                        len({d.oid for d in dets}) == 1,
                        "Instance labels cannot span different CADs",
                    )
                subset = replace(local, detections=dets)
                refined, initial, stats = self._solve(subset)
                if label is not None or len(groups) > 1:
                    for bank, dest in ((refined, final), (initial, base)):
                        for p in bank:
                            evidence = dict(p.get("evidence", {}))
                            if label is not None:
                                evidence["instance"] = label
                            evidence["indices"] = [
                                [0, indexes[k]] for _, k in evidence.get("indices", ())
                            ]
                            dest.append(dict(p, evidence=evidence))
                else:
                    final.extend(refined)
                    base.extend(initial)
                parts.append(stats)
        if len(parts) == 1:
            details.update(parts[0])
        elif parts:
            details.update(
                kernel=parts[0]["kernel"],
                partitions=parts,
                identity_checks=sum(p.get("identity_checks", 0) for p in parts),
            )
        self.last_trace = details
        self.last_stack = details.get("ensemble", details["kernel"])
        return final, base, details

    @torch.inference_mode()
    def fuse(self, mode, base, single, load_view):
        """Fuse one static scene. Keys are (scene, camera) and rows are (CAD, score, R, t)."""
        require(mode in ("rgbd", "rgb"), "Unknown scene modality")
        require(single.keys() == base.keys(), "Missing per-camera predictions")
        engine = self.engine
        _check(engine)
        with engine._lock, torch.cuda.device(engine.device), torch.autocast("cuda", enabled=False):
            if mode == "rgbd":
                from .depth import scene

                valid = {k: r for k, r in single.items() if r}
                blocks = (
                    calibrate(valid, {str(o): m for o, (_, m) in self.models.items()})
                    if len(valid) > 1
                    else []
                )
                if not blocks or not self.polish:
                    return single, blocks, {}
                rows, stats = scene(
                    engine, single, self.models, load_view, blocks=blocks, crop_size=self.crop_size
                )
                return rows, blocks, stats
            from .color import rgb_blocks, rgb_scene
            from .prompts import prompts

            def prepare(key):
                v = load_view(key)
                return replace(v, detections=prompts(v))

            blocks = rgb_blocks(base, single, self.models)
            rows = (
                rgb_scene(base, single, self.models, prepare, engine.device, blocks=blocks)
                if self.polish
                else single
            )
            return rows, blocks, {}


def _representative(poses, view):
    """Keep every anonymous multi-object hypothesis, and one winner per named object."""
    if len(view.detections) == 1 and poses:
        return [max(poses, key=lambda p: p["score"])]
    if not any(d.instance is not None for d in view.detections):
        return poses
    result = []
    seen = set()
    for j in order(poses):
        p = poses[j]
        label = p.get("evidence", {}).get("instance")
        if label is not None and label in seen:
            continue
        seen.add(label)
        result.append(p)
    return result


def _components(blocks, keys):
    groups = []
    for block in blocks:
        cameras = {}
        for frame in block["frames"]:
            T = np.eye(4)
            T[:3, :3] = np.reshape(frame["Rcw"], (3, 3))
            T[:3, 3] = np.reshape(frame["tcw"], 3)
            cameras[keys[(block["scene"], frame["im"])]] = T
        ref = min(cameras)
        groups.append(
            {
                i: (np.eye(4) if i == ref else cameras[ref] @ np.linalg.inv(T))
                for i, T in cameras.items()
            }
        )
    return groups


def _rig(engine, views, models, size, polish):
    from .rig import predict as rig_predict

    poses, stats = rig_predict(engine, Observation(views, models), crop_size=size, polish=polish)
    out = []
    for p in poses:
        row = dict(p, oid=int(p["obj_id"]), origin="joint" if len(p["indices"]) > 1 else "single")
        row["indices"] = [list(k) for k in p["indices"]]
        if "support" in row:
            row["support"] = np.asarray(row["support"]).tolist()
        out.append(_export(row))
    return out, stats


def _component(frames, transforms, poses, stats):
    indexes = sorted(transforms)
    ref = indexes[0]
    for i in indexes:
        frames[i].update(reference=ref, view_to_ref=transforms[i].tolist())
    return dict(
        reference=ref,
        views=indexes,
        poses=poses,
        score_order=order(poses),
        joint_requests=int(stats.get("joint", 0)),
        edge_updates=int(stats.get("edge_updates", 0)),
        transferred=int(stats.get("transferred", 0)),
        stats=stats,
    )


@torch.inference_mode()
def predict(engine, scene, calibration, recheck, polish, *, crop_size):
    start = time.perf_counter()
    obs, mode = load_scene(scene, calibration, recheck)
    solver = PrecisionSolver(
        engine, obs.models, crop_size=crop_size, recheck=recheck, polish=polish
    )
    views = obs.views
    frames = []
    base = {}
    single = {}
    for i, view in enumerate(views):
        candidates, initial, trace = solver.frame(view)
        frames.append(dict(view=i, poses=candidates, score_order=order(candidates), trace=trace))
        base[0, i] = table(initial)
        single[0, i] = table(candidates)
    groups = []
    components = []
    fallback = []
    has_masks = any(v.detections for v in views)
    kernel = frames[0]["trace"]["kernel"]
    if len(views) > 1 and mode == "provided":
        kernel = "rig" if has_masks else "empty"
        transforms = {i: v.view_to_ref for i, v in enumerate(views)}
        # A calibrated rig returns poses in camera zero. Each joint request
        # includes that camera and at most seven other physical views.
        all_rows = []
        stats = {}
        if has_masks:
            for start_ix in range(1, len(views), 7):
                ids = [0, *range(start_ix, min(len(views), start_ix + 7))]
                window = [views[k] for k in ids]
                if not any(v.detections for v in window):
                    continue
                estimates, report = _rig(engine, window, solver.models, crop_size, polish)
                for row in estimates:
                    ev = row["evidence"]
                    ev["indices"] = [[ids[i], j] for i, j in ev["indices"]]
                all_rows.extend(estimates)
                for name, value in report.items():
                    stats[name] = stats.get(name, 0) + value
            if len(views) > 8:
                from auto6d.engine import select

                wrapped = [
                    dict(
                        oid=r["obj_id"],
                        indices=[tuple(ij) for ij in r["evidence"]["indices"]],
                        instance=r["evidence"].get("instance"),
                        pose=r,
                        R=r["R"],
                        t=r["t"],
                        score=r["score"],
                    )
                    for r in all_rows
                ]
                all_rows = [r["pose"] for r in select(wrapped, solver.models)]
        components.append(_component(frames, transforms, all_rows, stats))
    else:
        scene_stats = {}
        if len(views) > 1 and has_masks:
            kinds = {f["trace"]["kernel"] for f in frames if f["poses"]}
            # Only fuse compatible image grids. For a mixed sensor set the
            # per-camera depth has already entered the independent estimates.
            if (
                len(kinds) == 1
                and len({v.rgb.shape[:2] for v in views}) == 1
                and not any(d.instance is not None for v in views for d in v.detections)
            ):
                kind = next(iter(kinds))
                kernel = "static_" + kind
                fused, blocks, scene_stats = solver.fuse(kind, base, single, lambda k: views[k[1]])
                groups = _components(blocks, {key: key[1] for key in single})
                for i, f in enumerate(frames):
                    if fused[0, i] is single[0, i]:
                        continue
                    f["scene_poses"] = [
                        _export(dict(oid=o, score=q, R=r, t=t, origin="scene", indices=[]))
                        for o, q, r, t in fused[0, i]
                    ]
            if not groups and (len(views) == 2 or kernel not in ("static_rgb", "static_rgbd")):
                from auto6d.scene.calibration import estimate

                groups = estimate(frames, solver.models)
                # Uncalibrated two-view pairs or heterogeneous cameras can
                # still use the rig solver once registration is reliable.
                for group in groups:
                    ids = sorted(group)
                    if len(ids) > 8 or not polish:
                        continue
                    window = [replace(views[j], view_to_ref=group[j]) for j in ids]
                    merged, _ = _rig(engine, window, solver.models, crop_size, polish)
                    if merged:
                        for row in merged:
                            ev = row["evidence"]
                            ev["indices"] = [[ids[i], j] for i, j in ev["indices"]]
                        frames[ids[0]]["scene_poses"] = merged
        if len(views) == 1:
            groups = [{0: np.eye(4)}]
        else:
            fallback = sorted(set(range(len(views))) - {i for g in groups for i in g})
            groups.extend({i: np.eye(4)} for i in fallback)
        for transforms in sorted(groups, key=min):
            ref = min(transforms)
            rows = frames[ref].get("scene_poses", frames[ref]["poses"])
            components.append(
                _component(frames, transforms, _representative(rows, views[ref]), scene_stats)
            )
    first = components[0]
    return dict(
        method="Auto-6DPose",
        mode="standard",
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
            kernel=kernel,
            crop_size=crop_size,
            calibration=mode,
            unregistered=fallback,
            components=len(components),
            cameras=len(frames),
            identity_checks=sum(f["trace"].get("identity_checks", 0) for f in frames),
        ),
    )
