"""Auto-6DPose. One checkpoint and one input-driven inference policy."""

from __future__ import annotations
from dataclasses import replace
import math, time
from contextlib import nullcontext
from threading import RLock
from tools.inference_cache import InferenceCache, active
import numpy as np
import torch
from infer_pose import load_model
from tools import v11xtra_pipeline as adaptive
from tools.v11_state import require
from . import inputs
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


def _ensemble(net, frame, labels, device):
    if active() is not None:
        from .ensemble import run_frame

        poses, *_, stats = run_frame(net, frame, device, stats=active().stats)
    else:
        poses, *_, stats = adaptive.run_frame(
            net, frame, device, stack="adaptive", with_roll3=True
        )
    return [
        dict(
            oid=labels[int(p["obj_id"])],
            score=float(p["score"]),
            R=np.reshape(p["R"], 9).tolist(),
            t=np.reshape(p["t"], 3).tolist(),
            indices=[],
            origin="ensemble",
        )
        for p in poses
    ], stats["finish"]["stack"]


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
        cache_mib=1536,
    ):
        self.device = adaptive.configure_device(device)
        self.net = load_model(checkpoint, self.device)
        if metric is not None and rgb_weights is not None:
            raise ValueError("Choose just one monocular range estimator")
        self.metric = metric
        self._rgb_weights = rgb_weights
        self._rgb = None
        self._lock = RLock()
        self.runtime = (
            InferenceCache(self.net.bank, limit_bytes=int(cache_mib * 2**20))
            if optimize
            else None
        )

    def clear_cache(self):
        """Release all reusable CAD state before replacing any weights in place."""
        with self._lock:
            if self.runtime is not None:
                self.runtime.clear()

    @torch.inference_mode()
    def predict(self, observation):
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
                output = self._predict(observation, start)
                if state is not None:
                    output["trace"]["runtime"] = state.summary()
                return output

    def _predict(self, observation, start):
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
            cameras=len(views),
            depth_cameras=sum(
                v.depth is not None and bool(v.depth.any()) for v in views
            ),
            masks=[len(v.detections) for v in views],
            active_cads=len(obs.models),
            associated=len(groups),
        )
        rows = []
        ensemble, labels = inputs.ensemble(views[0], obs.models, canonical=True)
        if ensemble is not None:
            rows, trace["ensemble"] = _ensemble(self.net, ensemble, labels, self.device)
        solver = Solver(self.net, obs, self.device, self.metric)
        if len(views) > 1 or ensemble is None:
            candidates = []
            for g in groups:
                r = solver.solve(g)
                if r is not None:
                    candidates.append(dict(r, origin="joint"))
            joint = select(candidates, obs.models)
            used = {k for r in joint for k in r["indices"]}
            if ensemble is not None:
                # The reference estimates can recover missed associations. Do not vote twice.
                for p in rows:
                    p["score"] *= 0.65
            rows.extend(joint)
            count = 0
            for i, v in enumerate(views):
                if i == 0 and ensemble is not None:
                    continue
                for j, det in enumerate(v.detections):
                    if (i, j) in used:
                        continue
                    r = solver.solve(_singleton(v, i, j))
                    count += 1
                    if r is not None:
                        if len(views) > 1:
                            r["score"] *= 0.60
                        rows.append(dict(r, origin="single"))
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
            step=self.net.provenance["step"],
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
        result["seconds"] = time.perf_counter() - start
        return result

    @torch.inference_mode()
    def predict_high_precision(
        self, scene, *, calibration="auto", recheck=True, polish=True
    ):
        """Run high-precision inference. Unregistered views retain their local frame."""
        from .scene import run

        with self._lock, torch.cuda.device(self.device), torch.autocast(
            "cuda", enabled=False
        ):
            return run(self, scene, calibration, recheck, polish)
