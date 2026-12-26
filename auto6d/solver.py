"""Run the same pose network for 1–8 cameras. Public poses map CAD mm into view 0."""

from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from tools import observation_data as adapter
from tools.crop_size import DEFAULT_CROP_SIZE
from .inputs import depth_supported
from . import camera, rank, contours, depth, appearance


def request(views, group, cad, device, *, crop_size=DEFAULT_CROP_SIZE, owner=None):
    """Crop each linked mask and express the rig relative to the first linked camera."""
    first = views[group.indices[0][0]].view_to_ref
    inv = np.linalg.inv(first)
    records = []
    transforms = []
    active = []
    for i, j in group.indices:
        v = views[i]
        obs = v.detections[j]
        rec = None if owner is None else owner.crops.get((i, j))
        if rec is None:
            usable = depth_supported(v, obs)
            z = None
            if usable:
                if owner is None:
                    z = v.depth * 0.001
                else:
                    if i not in owner.depth_metres:
                        owner.depth_metres[i] = v.depth * 0.001
                    z = owner.depth_metres[i]
            crop = adapter.request(
                v.rgb, obs.mask, z, v.K, {}, device, usable, crop_size=crop_size
            )
            if owner is not None:
                size = sum(v.untyped_storage().nbytes() for v in crop.values())
                if owner.crop_bytes + size <= 192 << 20:
                    owner.crops[i, j] = (crop, usable)
                    owner.crop_bytes += size
        else:
            crop, usable = rec
        records.append(crop)
        T = inv @ v.view_to_ref
        T[:3, 3] *= 0.001
        transforms.append(T)
        active.append(usable)
    transforms[0] = np.eye(4)
    x = {key: torch.cat([z[key] for z in records], 1) for key in records[0]}
    if not any(active):
        x.pop("depth")
    x["view_to_ref"] = torch.as_tensor(
        np.stack(transforms), device=device, dtype=torch.float32
    )[None]
    return {**x, **cad}, active


def transform_pose(row, T):
    q = T[:3, :3]
    return dict(
        row,
        R=(q @ np.reshape(row["R"], (3, 3))).ravel().tolist(),
        t=(q @ row["t"] + T[:3, 3]).tolist(),
    )


def _interpolate(row, R, t, c, factor):
    a = np.reshape(row["R"], (3, 3))
    b = np.reshape(R, (3, 3))
    w = Rotation.from_matrix(b @ a.T).as_rotvec()
    r = Rotation.from_rotvec(w * factor).as_matrix() @ a
    center = (1 - factor) * (a @ c + row["t"]) + factor * (b @ c + t)
    return dict(row, R=r.ravel().tolist(), t=(center - r @ c).tolist())


def _views(net, x):
    first = camera.shortlist(net(x))
    alt, back = camera.transform(x, quarter=2, anchor=x["rgb"].shape[1] - 1)
    other = camera.shortlist(net(alt), back)
    return {k: torch.stack([v, other[k]]) for k, v in first.items()}


class Solver:
    def __init__(
        self, net, obs, device, metric=None, *, crop_size=DEFAULT_CROP_SIZE, fast=False
    ):
        self.crop_size = crop_size
        self.fast = fast
        self.net = net
        self.obs = obs
        self.device = device
        self.cads = {}
        self.sensor = []
        self.metric = metric
        self.ranges = {}
        self.geometry = {}
        self.edges = {}
        self.depth_metres = {}
        self.crops = {}
        self.crop_bytes = 0
        self.appearance = {}
        self.calls = 0
        for i, v in enumerate(obs.views):
            if v.depth is not None:
                self.sensor.append(
                    (v.K, v.view_to_ref, torch.as_tensor(v.depth, device=device))
                )

    def _project(self, rows, o, center):
        # Independent physical cameras only. A rotation of an input is not a new camera.
        mesh = {o: self.obs.models[o]}
        if len(self.obs.views) > 1:
            if o not in self.edges:
                self.edges.update(contours.bank_for(mesh, self.device))
            for j, item in enumerate(
                contours.refine(self.obs.views, rows, self.edges, self.device)
            ):
                p = rows[j]
                edge = item["edge"]
                if item["moved"]:
                    p = _interpolate(p, item["R_new"], item["t_new"], center, 0.25)
                    edge += 0.25 * item["gain"]
                p["edge"] = edge
                p["score"] *= math.exp(2.5 * (min(0.65, edge) - 0.65))
                p["merit"] += 0.15 * edge
                rows[j] = p
        if self.sensor:
            if o not in self.geometry:
                self.geometry.update(depth.bank_for(mesh, self.device))
            for j, item in enumerate(
                depth.refine(self.sensor, rows, self.geometry, self.device)
            ):
                p = rows[j]
                if item["step"]:
                    p = _interpolate(p, item["R"], item["t"], center, 0.48)
                if item["live"] > 0.4:
                    p["score"] *= math.exp(1.25 * (min(0.53, item["evidence"]) - 0.53))
                    p["merit"] += 0.23 * item["evidence"]
                p["surface"] = dict(
                    step=item["step"], evidence=item["evidence"], live=item["live"]
                )
                rows[j] = p
        return rows

    def solve(self, group):
        o = group.oid
        views = self.obs.views
        mesh, info = self.obs.models[o]
        if o not in self.cads:
            self.cads[o] = adapter.cad_entry(mesh, info, self.device)
        from tools.inference_cache import active

        runtime = active()
        x, available = request(
            views,
            group,
            self.cads[o],
            self.device,
            crop_size=self.crop_size,
            owner=self if runtime else None,
        )
        if self.fast:
            first = camera.shortlist(self.net(x), k=4)
            netrows = {name: value.unsqueeze(0) for name, value in first.items()}
            self.calls += 1
        else:
            netrows = _views(self.net, x)
            self.calls += 2
        rows = rank.shortlist(x, netrows)
        if not rows:
            return None
        i, j = group.indices[0]
        v = views[i]
        if len(group.indices) == 1 and not available[0]:
            det = v.detections[j]
            rows = appearance.refine(
                v,
                det,
                mesh,
                info,
                rows,
                self.device,
                prepared=self.appearance if runtime else None,
            )
            if self.metric is not None:
                if i not in self.ranges:
                    self.ranges[i] = self.metric.predict(v)
                rows = self.metric.align(v, det, self.cads[o], self.ranges[i], rows)
        center = mesh.bounds.mean(0)
        rows = [transform_pose(dict(row, oid=o), v.view_to_ref) for row in rows]
        rows = [
            p
            for p in rows
            if p["t"][2] > 0 and math.isfinite(p["score"]) and p["score"] > 0
        ]
        if not rows:
            return None
        if group.center is not None:
            if not any(
                sorted(p["support"])[-2] >= 0.22
                and np.linalg.norm(
                    np.reshape(p["R"], (3, 3)) @ center + p["t"] - group.center
                )
                < 0.8 * info["diameter"]
                for p in rows
            ):
                T = v.view_to_ref
                point = T[:3, :3].T @ (group.center - T[:3, 3])
                rescued = rank.recenter(x, netrows, point)
                if self.fast:
                    rescued = rescued[:1]
                    rows = rows[:1]
                rows.extend(transform_pose(dict(row, oid=o), T) for row in rescued)
        self._project(rows, o, center)
        if group.center is not None:
            for p in rows:
                delta = np.reshape(p["R"], (3, 3)) @ center + p["t"] - group.center
                p["gap"] = float(np.linalg.norm(delta) / info["diameter"])
                p["merit"] -= 0.18 * min(1.0, p["gap"])
            rows = [
                p for p in rows if p["gap"] <= 0.8 and sorted(p["support"])[-2] >= 0.22
            ]
        if not rows:
            return None
        winner = max(rows, key=lambda p: p["merit"])
        strength = 0.20 + 0.80 * min(1.0, max(0.0, group.prior))
        winner["score"] *= strength
        return dict(
            winner,
            indices=list(group.indices),
            depth_views=sum(available),
            instance=v.detections[j].instance,
        )
