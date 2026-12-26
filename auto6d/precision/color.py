"""One color-only pose policy for anonymous 2D proposals and calibrated CADs."""

from collections import Counter, defaultdict
from dataclasses import replace
from copy import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from auto6d import Detection, Observation
from auto6d.contours import bank_for
from auto6d.metric import Metric
from auto6d.rgb import certainty, repeated, soft, surface
from auto6d.scene import bundle, consistency, decide, epipolar, mono, multiview
from auto6d.scene.tracks import Symmetry
from auto6d.scene.volumes import Surfaces, Volumes
from tools.cad_key import appearance_key
from tools.crop_size import validate_crop_size

from .multiview.pipeline import calibrate
from .color_evidence import combine_contour, image_fit, texture
from .color_identity import collect, plan, setup
from .color_fusion import FrameAssets, compete


def anonymous(view):
    """Keep only image evidence and CAD claims, including when called outside the runner."""
    if view.depth is not None:
        raise ValueError("Color inference cannot use sensor depth")
    masks = [Detection(p.oid, p.mask, p.score, instance=p.instance) for p in view.detections]
    return replace(view, detections=masks, clock={}, frame_key=(0, 0))


def repeated_labels(view, poses, models):
    """Require three spatially separated sites for a rotation search on repeated objects."""
    stride = max(1, round(max(view.rgb.shape[:2]) / 256))
    occupied = defaultdict(list)
    for p in sorted(poses, key=lambda r: -r["score"])[:48]:
        if p["score"] < 0.08:
            break
        links = p["evidence"]["indices"]
        if len(links) != 1 or links[0][0] != 0:
            continue
        d = view.detections[links[0][1]]
        if d.oid != p["obj_id"]:
            raise ValueError("Proposal index changed after pose inference")
        mask = d.mask[stride // 2 :: stride, stride // 2 :: stride]
        area = np.count_nonzero(mask)
        if area < 6:
            continue
        mesh, info = models[d.oid]
        center = np.reshape(p["R"], (3, 3)) @ mesh.bounds.mean(0) + p["t"]
        sites = occupied[d.oid]
        if any(
            np.linalg.norm(center - xyz) < 0.33 * info["diameter"]
            or np.count_nonzero(mask & other) > 0.50 * min(area, n)
            for xyz, other, n in sites
        ):
            continue
        sites.append((center, mask, area))
    return {o for o, sites in occupied.items() if len(sites) >= 3}


def calibrated_centers(view, models, rows, trace, prior, device):
    """Replace the applied per-image range bias by the shared catalog correction.

    Evaluate contour residuals at the corrected range. Keep the original ray for
    subtraction of the common image-plane drift across independent CADs.
    """
    labels = np.asarray([p["obj_id"] for p in rows])
    R = np.asarray([p["R"] for p in rows]).reshape(-1, 3, 3)
    original = np.asarray([p["t"] for p in rows])
    q = np.asarray([p["score"] for p in rows])
    geometry = {
        o: dict(center=m.bounds.mean(0), surface=m.visual.kind in ("vertex", "texture"))
        for o, (m, _) in models.items()
    }
    calibration, shift, gain = prior
    bias = dict(trace["biases"]["local"])
    shared = certainty.camera_bias(trace) if trace["scale_consensus"] else None
    for o in calibration.keys() & bias.keys():
        if shared is not None:
            bias[o] = shared
        if trace["scale_vote"]:
            value, w = trace["scale_vote"]
            bias[o] = (1 - w) * bias[o] + w * value
    move = np.asarray(
        [(shift - bias[o]) * gain if o in calibration and o in bias else 0.0 for o in labels]
    )
    centers = original + (R @ np.stack([geometry[o]["center"] for o in labels])[..., None])[..., 0]
    adjusted = original + centers * np.expm1(move[:, None])
    ids = np.argsort(-q, kind="stable")[:36]
    ids = ids[q[ids] > 0.007]
    measurements = np.zeros((len(rows), 12))
    if len(ids):

        def tensor(x):
            return torch.tensor(np.asarray(x), device=device, dtype=torch.float32)

        bank = bank_for({o: models[o] for o in set(labels[ids])}, device)
        measurements[ids] = mono.registration(
            tensor(view.rgb).permute(2, 0, 1)[None] / 255,
            bank,
            tensor(view.K),
            labels[ids].tolist(),
            tensor(R[ids]),
            tensor(adjusted[ids]),
        )
    score, shifted = combine_contour(q, R, original, adjusted, labels, geometry, measurements)
    return [dict(p, score=float(a), t=b.tolist()) for p, a, b in zip(rows, score, shifted, strict=True)]


def additional_pose(models, poses, claim, candidate):
    """Accept only new CAD explanations that fit the mask and nearby physical scale."""
    o = candidate["obj_id"]
    support = float(candidate["evidence"]["support"][0])
    q = candidate["score"]
    if o != claim["o"] or support < 0.62 or q < 0.075:
        return None

    def center(p):
        pivot = models[p["obj_id"]][0].bounds.mean(0)
        return np.asarray(p["R"]).reshape(3, 3) @ pivot + p["t"]

    xyz = center(candidate)
    if xyz[2] <= 1 or claim["zref"] <= 0:
        return None
    gap = abs(math.log(xyz[2] / claim["zref"]))
    if gap > 0.325:
        return None
    trust = math.exp(-0.5 * (gap / 0.255) ** 2)
    value = q * (0.36 + 0.64 * trust) * np.clip((support - 0.26) / 0.43, 0.13, 1.1)
    value *= np.clip(0.89 + 0.8 * (claim["prior"] - 0.4) + 0.57 * claim["gain"], 0.55, 1.18)
    if value < 0.065:
        return None
    rival = 0.0
    for p in poses:
        seen = center(p)
        if seen[2] <= 0:
            continue
        diameter = min(models[o][1]["diameter"], models[p["obj_id"]][1]["diameter"])
        lateral = np.linalg.norm(xyz[:2] / xyz[2] - seen[:2] / seen[2]) * min(xyz[2], seen[2])
        depth = abs(xyz[2] - seen[2])
        if p["obj_id"] == o and lateral < 0.16 * diameter and depth < 0.39 * diameter:
            return None
        if lateral < 0.17 * diameter and depth < 0.21 * diameter:
            rival = max(rival, p["score"])
    value *= np.clip(1.06 - rival, 0.2, 1.0)
    if value < 0.065:
        return None
    return dict(candidate, score=float(value))


class RGB:
    """Single-view RGB inference with optional calibrated monocular range."""

    def __init__(
        self,
        engine,
        models,
        rgb_weights=None,
        *,
        crop_size=384,
        recheck=True,
        polish=True,
        require_da3=False,
    ):
        self.crop_size = validate_crop_size(crop_size)
        self.recheck = recheck
        self.polish = polish
        self.models = models
        # The network, lock and inference cache are shared. Only the local
        # predictor skips the standard API's additional RGB refinement.
        self.owner = engine
        self.engine = copy(engine)
        self.engine._rgb_weights = None
        self.engine._rgb = None
        configured = engine._rgb_weights
        weights = configured if rgb_weights is None else rgb_weights
        if engine.metric is not None and weights is not None:
            raise ValueError("Choose one monocular range estimator")
        self.metric = None
        if weights is not None:
            if configured is not None and Path(configured).resolve() == Path(weights).resolve():
                from ..rgb import ImageRefinement

                with engine._lock:
                    if engine._rgb is None:
                        engine._rgb = ImageRefinement(weights, engine.device)
                    self.metric = engine._rgb.metric
            else:
                self.metric = Metric(weights, engine.device)
        elif type(engine.metric) is Metric:
            # A Metric provided at construction can serve this stage directly.
            self.metric = engine.metric
            self.engine.metric = None
        elif require_da3:
            raise ValueError("This RGB configuration requires DA3METRIC-LARGE weights")
        self.range_estimator = (
            "DA3METRIC-LARGE"
            if self.metric is not None
            else ("custom" if self.engine.metric is not None else "none")
        )
        self.trials = {}
        self.prior = ({}, 0.0, 0.0)
        if self.metric is not None:
            records = json.loads((Path(repeated.__file__).parent / "render_trials.json").read_bytes())[
                "trials"
            ]
            self.trials = {o: records.get(appearance_key(m), []) for o, (m, _) in models.items()}
            self.prior = mono.catalog_prior(models)
        self.arena = {}
        self.bank = None
        self.last_trace = {}

    def _predict(self, obs):
        # The RGB policy uses a short-lived predictor without secondary range
        # refinement. Only the original engine owns the persistent CUDA graphs.
        from .rgbd_graph import request_network

        with self.owner._lock:
            local = copy(self.engine)
            local.net = request_network(self.owner, self.crop_size, len(obs.views[0].detections))
            return local._solve_masks(obs, crop_size=self.crop_size)

    def review(self, view, poses):
        if (
            not self.recheck
            or len(self.models) <= 1
            or len(view.detections) <= 1
            or any(d.instance is not None for d in view.detections)
            or not any(p["score"] > 0.11 for p in poses)
        ):
            return poses
        if self.bank is None:
            self.bank = setup(self.models)
        requests = plan(collect(view, self.bank, poses))
        if not requests:
            return poses
        (claim,) = requests
        j = int(claim["mask"])
        original = view.detections[j]
        alternate = Detection(claim["o"], original.mask, claim["prior"])
        obs = Observation([replace(view, detections=[alternate])], self.models)
        self.last_trace["identity_checks"] = 1
        for candidate in self._predict(obs)["poses"]:
            verified = additional_pose(self.models, poses, claim, candidate)
            if verified is not None:
                verified["evidence"] = dict(verified["evidence"], indices=[[0, j]])
                self.last_trace["identity_changes"].append(
                    dict(index=j, original=original.oid, alternative=claim["o"])
                )
                return poses + [verified]
        return poses

    @torch.inference_mode()
    def solve(self, obs):
        (view,) = obs.views
        view = anonymous(view)
        self.last_trace = dict(
            crop_size=self.crop_size,
            cameras=1,
            identity_checks=0,
            identity_changes=[],
            da3=False,
            range_estimator=self.range_estimator,
            photo={},
        )
        active = dict.fromkeys(d.oid for d in view.detections)
        if not active:
            return [], []
        frame = Observation([view], {o: self.models[o] for o in active})
        dev = self.engine.device
        with torch.cuda.device(dev):
            result = self._predict(frame)
            rows = result["poses"]
            self.last_trace.update(result["trace"])
            if not rows:
                return [], []
            if self.polish:
                labels = repeated_labels(view, rows, frame.models)
                if labels:
                    checked, _ = texture(frame, rows, dev)
                    rows = [
                        new if p["obj_id"] in labels else p for p, new in zip(rows, checked, strict=True)
                    ]
            if self.metric is None:
                # A custom range estimator, if supplied, ran inside the SDK's
                # candidate solver. Geometric and image checks remain available.
                base = rows
                trace = dict(biases={"local": {}}, scale_consensus=False, scale_vote=None)
            else:
                local, trace = surface.refine(frame, rows, self.metric, self.trials)
                trusted = {
                    p["obj_id"] for p in rows if p["score"] >= 0.16 and p["obj_id"] in trace["samples"]
                }
                trace.update(photo=0.0, sources=len(trusted))
                base, summary = certainty.finalize(local, trace, soft.ownership(frame, local, dev))
                trace.update(summary)
                self.last_trace.update(da3=True, supported_cads=len(trusted), anchors=trace["anchors"])
            poses = base
            if self.polish:
                aligned = calibrated_centers(view, self.models, base, trace, self.prior, dev)
                measurements = image_fit(self.models, aligned, view, self.arena, dev)
                stats = Counter()
                poses = [
                    mono.combine(row, measurements.get(i), stats, self.prior[2])
                    for i, row in enumerate(aligned)
                ]
                self.last_trace["photo"] = dict(stats)
            return self.review(view, poses), base


def _camera_keys(base, single):
    if base.keys() != single.keys():
        raise ValueError("Registration and refined predictions require the same images")
    return {(0, j): key for j, key in enumerate(base) if base[key] and single[key]}


def rgb_blocks(base, single, models):
    """Estimate camera components using local indices in observation order."""
    key_map = _camera_keys(base, single)
    if len(key_map) < 3:
        return []
    info = {str(o): v for o, (_, v) in models.items()}
    anchors = {
        index: [(o, float(np.power(q / (q + 0.30), 0.86)), r, t) for o, q, r, t in base[key]]
        for index, key in key_map.items()
    }
    return calibrate(anchors, info)


@torch.inference_mode()
def rgb_scene(base, single, models, load_view, device, *, blocks=None):
    """Fuse color observations using computed or previously estimated camera components."""
    key_map = _camera_keys(base, single)
    if blocks is None:
        blocks = rgb_blocks(base, single, models)
    info = {str(o): v for o, (_, v) in models.items()}
    basic = {j: base[k] for j, k in key_map.items()}
    refined = {j: single[k] for j, k in key_map.items()}
    output = dict(single)
    assets = FrameAssets(models, lambda j: anonymous(load_view(key_map[j])))
    bank = Surfaces(assets, device)
    volume = Volumes(bank)
    for block in blocks:
        if len(block["frames"]) < 3:
            continue
        keys, cams, observations, tracks = bundle.init(block, basic, info)
        if len(tracks) < 2:
            continue
        rig = bundle.Rig(block, tracks, cams, observations, info)
        for eps in (0.05, 0.025, 0.016, 0.013, 0.011, 0.010):
            rig.update(rig.centers(eps))
        for key in keys:
            assets.views[key] = assets.load_view(key)
        if len({v.rgb.shape[:2] for v in assets.views.values()}) != 1:
            assets.views.clear()
            continue
        sample = multiview.optimize(bank, volume, keys, rig, tracks)
        store = {k: epipolar.describe(assets.views[k]) for k in keys}
        assets.views.clear()
        pairs = dict(epipolar.edges(pair, store) for pair in sorted(epipolar.request(sample)))
        sample, _ = epipolar.align(sample, {k: v for k, v in pairs.items() if len(v)})
        sample, _ = multiview.recenter(sample, refined)
        sample = consistency.corroborate(sample, refined, info)
        merged, _ = decide.merge(sample, refined, info, "photo")
        output.update((key_map[j], rows) for j, rows in merged.items())
    catalog = {o: Symmetry(v) for o, (_, v) in models.items()}
    return {k: compete(rows, catalog) for k, rows in output.items()}
