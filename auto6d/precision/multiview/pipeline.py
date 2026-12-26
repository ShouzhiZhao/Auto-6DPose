"""Fuse independent reference-camera predictions into per-image pose estimates."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
from pycocotools import mask as coco

from auto6d import Detection, View
from auto6d.association import Group
from auto6d.scene.anchors import frame, shape
from auto6d.scene.adjust import solve
from auto6d.scene.edges import register
from auto6d.scene.volumes import Surfaces, Volumes
from auto6d.solver import request, _views, rank, adapter

from .compete import Compare
from .fusion import forward
from .matching import correspond
from .polish import evidence
from .regroup import requests
from .scene import fuse
from .verify import verify


def calibrate(frames, info):
    """Estimate world-to-camera extrinsics from unscaled scores and CAD symmetries."""
    scenes = {key[0] for key in frames}
    if len(scenes) != 1:
        raise ValueError("Expected independent detections for one nonempty scene")
    catalog = {int(o): shape(model) for o, model in info.items()}
    cameras = []
    for key in sorted(frames):
        scene, im = key
        table = np.array(
            [
                [scene, im, oid, score, *rotation, *translation, 0.0]
                for oid, score, rotation, translation in frames[key]
            ],
            dtype=float,
        )
        if table.shape != (len(frames[key]), 17):
            raise ValueError(f"Missing or malformed predictions in {key}")
        cameras.append(frame(im, table, catalog))

    edges = []
    for i, a in enumerate(cameras):
        if a.n < 2 or not a.high.any():
            continue
        for j in range(i + 1, min(len(cameras), i + 51)):
            candidate = register(i, j, a, cameras[j], catalog)
            if candidate is not None:
                edges.append(candidate)
    return solve(next(iter(scenes)), cameras, edges, catalog) if edges else []


def joint_prediction(engine, models, job, keys, cameras, observations, cache, crop_size):
    """Run the frozen two-orientation network on two to four linked masks."""
    oid = job["oid"]
    first_R, first_t = cameras[job["indices"][0][0]]
    views = []
    for image, index in job["indices"]:
        K, depth, rgb, proposals = observations[image]
        _, source, _, rle = proposals[index]
        mask = coco.decode(rle).astype(bool)
        if mask.shape != depth.shape or not mask.any():
            raise ValueError(f"Invalid proposal for {keys[image]}")
        rotation, translation = cameras[image]
        transform = np.eye(4)
        if views:
            transform[:3, :3] = first_R @ rotation.T
            transform[:3, 3] = first_t - transform[:3, :3] @ translation
        views.append(
            View(
                rgb,
                K,
                transform,
                depth,
                [Detection(oid, mask, 1.0, source)],
                keys[image],
            )
        )
    if oid not in cache:
        cache[oid] = adapter.cad_entry(*models[oid], engine.device)
    group = Group(oid, tuple((i, 0) for i in range(len(views))), 1.0)
    inputs, _ = request(views, group, cache[oid], engine.device, crop_size=crop_size)
    from ..rgbd_graph import request_network

    net = request_network(engine, crop_size, 1)
    return rank.shortlist(inputs, _views(net, inputs))


def _process(
    engine, models, frames, info, block, load_frame, bank, volumes, cache, stats, crop_size
):
    keys = [(block["scene"], v["im"]) for v in block["frames"]]
    cameras = [(np.asarray(v["Rcw"]), np.asarray(v["tcw"])) for v in block["frames"]]
    observations = [load_frame(k) for k in keys]
    images = [(K, z) for K, z, _, _ in observations]
    if len({z.shape for K, z in images}) != 1:
        raise ValueError("Expected the same RGB-D image size throughout a static block")
    sample = fuse(block, frames, info, bank, volumes, images)
    if sample is None:
        return {}
    sample["advantage"] = Compare(bank)(sample, images)
    sample["adjust"] = evidence(images, bank, sample)
    matches = correspond(sample, images, cameras, bank, [v[3] for v in observations])
    jobs = requests(sample, matches, cameras, info)
    for job in jobs:
        job["rows"] = joint_prediction(
            engine, models, job, keys, cameras, observations, cache, crop_size
        )
    confirmed = verify(bank, images, cameras, jobs, info, stats)
    predictions, counts = forward(sample, matches, confirmed, frames, info)
    stats.update(counts)
    return predictions


@torch.inference_mode()
def detect_scene(engine, frames, models, load_frame, *, blocks, crop_size):
    """Return a mapping with a pose list for every input key, plus counters.

    frames[(scene_id, im_id)] is an ordered list of (oid, score, R9, t3).
    models maps integer IDs to (mesh_in_mm, mesh metadata).
    load_frame(key) returns K, optical Z in mm, RGB uint8, and ordered proposals.
    A proposal is (oid, source, score, compressed COCO RLE).
    """
    if (
        engine.net.training
        or torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cudnn.allow_tf32
    ):
        raise RuntimeError("Scene inference needs evaluation mode and strict FP32")
    info = {str(o): meta for o, (_, meta) in models.items()}
    stats = Counter(frames=len(frames), components=len(blocks))
    outputs = dict(frames)
    cache = {}
    # Associate CAD slots with all linked requests in this scene. An external
    # benchmark runner owns its own scope and must retain its original path.
    private = engine.precision_graph and engine.runtime is not None and "forward" not in vars(engine.net)
    with (
        engine._lock,
        torch.cuda.device(engine.device),
        torch.autocast("cuda", enabled=False),
        engine.runtime.observation() if private else nullcontext(),
    ):
        bank = Surfaces(SimpleNamespace(models=models), engine.device)
        volumes = Volumes(bank)
        for block in blocks:
            if len(block["frames"]) < 3:
                continue
            updated = _process(
                engine,
                models,
                frames,
                info,
                block,
                load_frame,
                bank,
                volumes,
                cache,
                stats,
                crop_size,
            )
            outputs.update(updated)
        torch.cuda.synchronize(engine.device)
    return outputs, dict(stats)
