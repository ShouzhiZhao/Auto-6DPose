"""Cross-camera silhouette fitting and optical-depth refinement."""

import cv2
import numpy as np
import torch

from auto6d import contours, depth
from auto6d.solver import _interpolate
from auto6d.scene.rig import proposal
from tools.validation import require


def edge_project(obs, groups, dev):
    allrows = [p for group in groups for p in group]
    if not allrows or len(obs.views) < 2:
        return 0
    updates = 0
    geom = contours.bank_for({o: obs.models[o] for o in set(q["oid"] for q in allrows)}, dev)
    chunk = max(4, 64 // len(obs.views))
    for start in range(0, len(allrows), chunk):
        part = allrows[start : start + chunk]
        for p, r in zip(part, contours.refine(obs.views, part, geom, dev), strict=True):
            edge = r["edge"]
            if r["moved"]:
                updates += 1
                t = _interpolate(
                    p,
                    r["R_new"],
                    r["t_new"],
                    obs.models[p["oid"]][0].bounds.mean(0),
                    0.25,
                )
                p.update(R=t["R"], t=t["t"])
                edge += 0.25 * r["gain"]
            p["edge"] = edge
    return updates


def measured(obs, groups, dev):
    sensors = [
        (v.K, v.view_to_ref, torch.as_tensor(v.depth, device=dev))
        for v in obs.views
        if v.depth is not None
    ]
    if not groups or not sensors:
        return groups
    rows = [[p.copy() for p in group] for group in groups]
    flat = [p for group in rows for p in group]
    bank = depth.bank_for({o: obs.models[o] for o in set(r["oid"] for r in flat)}, dev)
    chunk = max(4, 64 // len(sensors))
    for off in range(0, len(flat), chunk):
        part = flat[off : off + chunk]
        for p, r in zip(part, depth.refine(sensors, part, bank, dev), strict=True):
            if r["step"]:
                t = _interpolate(p, r["R"], r["t"], obs.models[p["oid"]][0].bounds.mean(0), 0.48)
                p.update(R=t["R"], t=t["t"])
            p.update(surface=r["evidence"], live=r["live"])
    return rows


def refine_rgb(views, models, rows):
    if len(views) < 2 or not rows:
        return rows, 0
    updates = 0
    sensors = []
    for v in views:
        inv = np.linalg.inv(v.view_to_ref)
        sensors.append(
            (
                cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY),
                np.ascontiguousarray(v.K, dtype=float),
                np.ascontiguousarray(inv[:3, :3], dtype=float),
                inv[:3, 3],
            )
        )
    bank = {}
    result = []
    for j, p in enumerate(rows):
        o = p["obj_id"]
        if j >= 32 and p["score"] <= 0.04:
            result.append(dict(p, score=p["score"] * 0.52))
            continue
        if o not in bank:
            mesh, meta = models[o]
            mid = mesh.bounds.mean(0)
            verts = np.ascontiguousarray(mesh.vertices - mid, dtype=float)
            faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
            require(
                faces.min() >= 0 and faces.max() < len(verts) and np.isfinite(verts).all(),
                "Invalid mesh",
            )
            bank[o] = verts, faces, mid, float(meta["diameter"])
        _, (_, score, R, t), moved = proposal(sensors, (o, p["score"], p["R"], p["t"]), bank[o], True)
        updates += int(moved)
        result.append(dict(p, score=score, R=R, t=t))
    return result, updates
