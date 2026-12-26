"""Three-orientation RGB-D inference and joint reconstruction of static scenes."""

from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import torch

from auto6d import Detection
from auto6d.engine import _export, _normalize, validate
from tools.validation import require
from . import votes
from .rgbd_graph import network


def grouped(view):
    """First occurrence defines the primary group. Group labels carry no model identity."""
    indices = {}
    masks = []
    for d in view.detections:
        slot = indices.setdefault(d.source, len(indices))
        require(slot < len(votes.ROLES), "Expected at most seven independent mask groups")
        masks.append(Detection(d.oid, d.mask, d.score, votes.ROLES[slot], d.instance))
    return replace(view, clock={}, detections=masks)


class RGBD:
    def __init__(self, engine, *, crop_size):
        self.engine = engine
        self.crop_size = crop_size

    @torch.inference_mode()
    def solve(self, obs):
        (view,) = obs.views
        e = self.engine
        with e._lock, torch.cuda.device(e.device), torch.autocast("cuda", enabled=False), (
            e.runtime.observation() if e.runtime is not None else nullcontext()
        ) as state:
            models = validate(obs)
            frame, labels = votes.prepare(grouped(_normalize(view)), models)
            frame.crop_size = self.crop_size
            stats = state.stats if state is not None else {}
            net = network(e, frame)
            result, *_, details = votes.run(net, frame, e.device, stats=stats)
            if net is not e.net:
                stats["rgbd_replay"] = dict(e._rgbd_graph.stats)
            self.last_trace = dict(
                ensemble=details["finish"]["stack"],
                orientations=3,
                selected_masks=len(frame.rows),
                runtime=dict(stats),
                identity_checks=0,
            )
            out = []
            for p in result:
                oid = labels[int(p["obj_id"])]
                evidence = dict(
                    oid=oid,
                    score=float(p["score"]),
                    R=p["R"],
                    t=p["t"],
                    indices=[],
                    origin="ensemble",
                )
                if len(view.detections) == 1:
                    evidence.update(
                        indices=[(0, 0)],
                        instance=view.detections[0].instance,
                        depth_views=1,
                        origin="single",
                    )
                out.append(_export(evidence))
            return out, out


def scene(engine, single, models, load_view, *, blocks, crop_size):
    """Use all original mask groups for scene verification. Keep camera rays in FP64."""
    from pycocotools import mask as coco
    from .multiview import detect_scene

    def load(key):
        v = load_view(key)
        proposals = [
            (d.oid, d.source, d.score, coco.encode(np.asfortranarray(d.mask, dtype=np.uint8)))
            for d in v.detections
        ]
        return np.asarray(v.K, dtype=np.float64).reshape(3, 3), v.depth, v.rgb, proposals

    return detect_scene(engine, single, models, load, blocks=blocks, crop_size=crop_size)
