"""Auto-6DPose. Shared checkpoint with Standard and Fast inference."""

from __future__ import annotations
from dataclasses import replace
import math, time
from contextlib import nullcontext
from threading import RLock
from tools.crop_size import DEFAULT_CROP_SIZE, validate_crop_size
from tools.inference_cache import InferenceCache
import numpy as np
import torch
from .model import load_model
from tools import inference_pipeline as adaptive
from tools.validation import require
from . import DEFAULT_GRAPH_CACHE_SIZE, inputs
from .schema import Observation
from .association import Group, associate
from .solver import Solver


def validate(obs):
    require(1 <= len(obs.views) <= 8, "Expected one to eight calibrated cameras")
    used = set()
    for i, v in enumerate(obs.views):
        inputs.extrinsic(v.view_to_ref)
        require(
            i or np.allclose(v.view_to_ref, np.eye(4)),
            "First view must be the reference",
        )
        inputs.classic._intrinsics(v.K)
        require(
            v.rgb.ndim == 3 and v.rgb.shape[2] == 3 and v.rgb.dtype == np.uint8,
            "Expected an RGB uint8 array",
        )
        if v.depth is not None:
            require(
                v.depth.shape == v.rgb.shape[:2]
                and v.depth.dtype.kind == "f"
                and np.isfinite(v.depth).all()
                and v.depth.min() >= 0,
                "Expected valid optical Z in mm",
            )
        for det in v.detections:
            require(
                type(det.oid) == int and det.oid >= 0 and det.oid in obs.models,
                "Undefined CAD",
            )
            require(
                det.mask.dtype == bool
                and det.mask.shape == v.rgb.shape[:2]
                and det.mask.any(),
                "Invalid mask",
            )
            require(
                math.isfinite(det.score) and det.score >= 0, "Invalid detection score"
            )
            used.add(det.oid)
    for o in used:
        mesh, info = obs.models[o]
        require(
            math.isfinite(info["diameter"]) and info["diameter"] > 0,
            "Invalid CAD diameter",
        )
    return {o: obs.models[o] for o in sorted(used)}


def _normalize(view):
    z = (
        None
        if view.depth is None
        else np.ascontiguousarray(view.depth, dtype=np.float32)
    )
    return replace(
        view,
        rgb=np.ascontiguousarray(view.rgb),
        K=inputs.classic._intrinsics(view.K),
        view_to_ref=inputs.extrinsic(view.view_to_ref),
        depth=z,
        detections=[
            replace(d, mask=np.ascontiguousarray(d.mask)) for d in view.detections
        ],
    )


def _singleton(view, i, j):
    d = view.detections[j]
    return Group(d.oid, ((i, j),), float(np.clip(d.score, 0, 1)))


def select(rows, models):
    """Consume each mask once and suppress same-CAD duplicates around physical centers."""
    accepted = []
    held = set()
    geometry = {
        o: (mesh.bounds.mean(0), mesh.extents, info["diameter"])
        for o, (mesh, info) in models.items()
    }
    for row in sorted(rows, key=lambda p: -p["score"]):
        if row["score"] <= 0 or held.intersection(row["indices"]):
            continue
        o = row["oid"]
        c, size, diameter = geometry[o]
        r = np.asarray(row["R"]).reshape(3, 3)
        x = r @ c + row["t"]
        duplicate = False
        for other, y, rot in accepted:
            if other["oid"] != o:
                continue
            if row.get("instance") and other.get("instance"):
                if row["instance"] == other["instance"]:
                    duplicate = True
                    break
                continue
            if np.linalg.norm(x - y) >= 0.19 * diameter:
                continue
            axes = np.concatenate((r.T, rot.T))
            extent = 0.5 * (abs(axes @ r) @ size + abs(axes @ rot) @ size)
            if np.max(abs(axes @ (x - y)) - extent) <= 0.015 * diameter:
                duplicate = True
                break
        if not duplicate:
            held.update(row["indices"])
            accepted.append((row, x, r))
    return [p for p, _, _ in accepted]


def _export(p):
    o = p["oid"]
    r = np.array(p["R"]).reshape(3, 3)
    t = np.array(p["t"])
    require(
        np.isfinite(r).all()
        and np.isfinite(t).all()
        and t.shape == (3,)
        and t[2] > 0
        and np.allclose(r.T @ r, np.eye(3), atol=0.003)
        and abs(np.linalg.det(r) - 1) < 0.003
        and math.isfinite(p["score"])
        and p["score"] >= 0,
        "Invalid pose",
    )
    trace = {
        k: p[k]
        for k in (
            "origin",
            "indices",
            "instance",
            "slot",
            "branch",
            "support",
            "depth_views",
            "appearance",
            "range",
            "surface",
            "gap",
            "recentered",
        )
        if k in p
    }
    return dict(
        obj_id=o,
        score=float(p["score"]),
        R=r.ravel().tolist(),
        t=t.tolist(),
        evidence=trace,
    )


class Auto6DPose:
    """A loaded network is reusable. All candidate and camera state is local to one call."""

    def __init__(
        self,
        checkpoint,
        device="cuda:0",
        *,
        metric=None,
        rgb_weights=None,
        optimize=True,
        precision_graph=True,
        graph_cache_size=DEFAULT_GRAPH_CACHE_SIZE,
        cache_mib=1536,
        crop_size=DEFAULT_CROP_SIZE,
    ):
        if type(graph_cache_size) is not int or graph_cache_size < 1:
            raise ValueError("graph_cache_size must be a positive integer")
        self.graph_cache_size = graph_cache_size
        self.crop_size = validate_crop_size(crop_size)
        self.device = adaptive.configure_device(device)
        self.net = load_model(checkpoint, self.device)
        if metric is not None and rgb_weights is not None:
            raise ValueError("Choose just one monocular range estimator")
        self.metric = metric
        self._rgb_weights = rgb_weights
        self._rgb = None
        self._lock = RLock()
        self.precision_graph = precision_graph
        self._rgbd_graph = None
        self._rgbd_requests = 0
        self.runtime = (
            InferenceCache(self.net.bank, limit_bytes=int(cache_mib * 2**20))
            if optimize
            else None
        )

    def _graph_trace(self, trace, *, enabled):
        graph = self._rgbd_graph
        trace.update(
            graph_enabled=enabled and graph is not None,
            graph_cache_size=self.graph_cache_size,
            graph_cache_entries=len(graph.cache) if graph is not None else 0,
            graph_totals=dict(graph.stats) if graph is not None else {},
        )

    def clear_cache(self):
        """Release all reusable CAD state before replacing any weights in place."""
        with self._lock:
            if self._rgbd_graph is not None:
                self._rgbd_graph.disable()
                self._rgbd_graph = None
            self._rgbd_requests = 0
            if self.runtime is not None:
                self.runtime.clear()

    @torch.inference_mode()
    def predict(
        self,
        observation,
        *,
        fast=False,
        calibration="auto",
        recheck=True,
        polish=True,
        crop_size=None,
    ):
        """Estimate poses in Standard mode, or pass fast=True for low latency.

        Fast accepts one image or a calibrated rig. Standard can additionally
        register a static scene and returns independent per-view estimates.
        """
        if type(fast) is not bool:
            raise TypeError("fast must be a boolean")
        size = validate_crop_size(self.crop_size if crop_size is None else crop_size)
        if fast:
            if calibration != "auto" or not recheck or not polish:
                raise ValueError("Scene options require Standard mode")
            return self._solve_masks(observation, crop_size=size, fast=True)

        from .precision import predict as solve_scene

        with self._lock, torch.cuda.device(self.device), torch.autocast(
            "cuda", enabled=False
        ):
            result = solve_scene(
                self, observation, calibration, recheck, polish, crop_size=size
            )
            self._graph_trace(
                result["trace"],
                enabled=self.precision_graph and "forward" not in vars(self.net),
            )
            return result

    @torch.inference_mode()
    def _solve_masks(self, observation, *, crop_size, fast=False):
        """Bounded Fast requests or two-orientation evidence for internal checks."""
        start = time.perf_counter()
        with self._lock, torch.cuda.device(self.device), torch.autocast(
            "cuda", enabled=False
        ):
            if (
                self.net.training
                or torch.get_float32_matmul_precision() != "highest"
                or torch.backends.cudnn.allow_tf32
            ):
                raise RuntimeError("Expected eval mode and strict FP32")
            with (
                self.runtime.observation()
                if self.runtime is not None
                else nullcontext()
            ) as state:
                output = self._solve_groups(observation, start, crop_size, fast=fast)
                if state is not None:
                    output["trace"]["runtime"] = state.summary()
                return output

    def _solve_groups(self, observation, start, crop_size, *, fast):
        obs = (
            observation
            if isinstance(observation, Observation)
            else inputs.load(observation)
        )
        obs = replace(
            obs, models=validate(obs), views=[_normalize(v) for v in obs.views]
        )
        views = obs.views
        diameters = {o: v[1]["diameter"] for o, v in obs.models.items()}
        groups = associate(views, diameters) if len(views) > 1 else []
        trace = dict(
            crop_size=crop_size,
            cameras=len(views),
            depth_cameras=sum(
                v.depth is not None and bool(v.depth.any()) for v in views
            ),
            masks=[len(v.detections) for v in views],
            active_cads=len(obs.models),
            associated=len(groups),
        )
        net = self.net
        if fast:
            from .precision.rgbd_graph import request_network

            trace.update(directions=1, shortlisted=4, refinement_limit=2)
            net = request_network(self, crop_size, sum(trace["masks"]))
        solver = Solver(
            net, obs, self.device, self.metric, crop_size=crop_size, fast=fast
        )
        candidates = []
        for group in groups:
            pose = solver.solve(group)
            if pose is not None:
                candidates.append(dict(pose, origin="joint"))
        joint = select(candidates, obs.models)
        used = {key for row in joint for key in row["indices"]}
        rows = list(joint)
        count = 0
        for i, view in enumerate(views):
            for j in range(len(view.detections)):
                if (i, j) in used:
                    continue
                pose = solver.solve(_singleton(view, i, j))
                count += 1
                if pose is not None:
                    if len(views) > 1:
                        pose["score"] *= 0.60
                    rows.append(dict(pose, origin="single"))
        rows = select(rows, obs.models)
        trace.update(
            single_requests=count,
            joint_accepted=len(joint),
            group_network_calls=solver.calls,
        )
        poses = [_export(p) for p in rows]
        torch.cuda.synchronize(self.device)
        result = dict(
            method="Auto-6DPose",
            camera="first",
            translation_unit="mm",
            rotation_order="row-major",
            poses=poses,
            trace=trace,
            score_order=sorted(range(len(poses)), key=lambda k: -poses[k]["score"]),
            seconds=time.perf_counter() - start,
            upstream_seconds=obs.detector_seconds,
        )

        if (
            self._rgb_weights is not None
            and len(views) == 1
            and views[0].depth is None
            and poses
        ):
            if self._rgb is None:
                from .rgb import ImageRefinement

                self._rgb = ImageRefinement(self._rgb_weights, self.device)
            result = self._rgb.refine(obs, result)
        if fast:
            result["mode"] = "fast"
            self._graph_trace(result["trace"], enabled=net is not self.net)
        result["seconds"] = time.perf_counter() - start
        return result
