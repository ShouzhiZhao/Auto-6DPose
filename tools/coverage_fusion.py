"""Add independent proposals without replacing or re-scoring accepted poses."""

from collections import defaultdict
import torch
from .validation import require
from .pose_fusion import symmetric_distances

METHOD = "uniform-rgbd.2 + two rolls and cross-checked alignment + coverage"


@torch.inference_mode()
def fuse(poses, extra_poses, bank):
    """Reject only metric duplicates of the same CAD in the same image.

    A small Euclidean displacement is insufficient for thin parts stacked at
    different depths. Also compare separation along axes of each object.
    """
    before = defaultdict(list)
    more = defaultdict(list)
    keys = set()
    for i, p in enumerate(poses + extra_poses):
        keys.add((p["scene_id"], p["im_id"]))
        if i < len(poses):
            before[p["obj_id"]].append(p)
        else:
            more[p["obj_id"]].append(i - len(poses))
    require(len(keys) <= 1, "Expected a single camera observation")
    remove = set()
    for label, idx in more.items():
        if label not in before:
            continue
        cad, group, _ = bank.cad(label)
        p, _, c, *_ = cad
        d = cad[-1]
        n = len(before[label])
        items = before[label] + [extra_poses[j] for j in idx]
        R = p.new_tensor([v["R"] for v in items]).reshape(-1, 3, 3)
        t = p.new_tensor([v["t"] for v in items])
        centers = t + R @ c
        delta = centers[n:, None] - centers[None, :n]
        extent = (p.amax(0) - p.amin(0)).clamp_min(0.005 * d)
        local_a = (R[None, :n].mT @ delta[..., None]).squeeze(-1)
        local_b = (R[n:, None].mT @ delta[..., None]).squeeze(-1)
        close = (torch.maximum(local_a.abs(), local_b.abs()) / extent).amax(-1) < 0.35
        dist, _, _ = symmetric_distances(R, t, group, d)
        duplicate = close & ((dist[n:, :n] < 0.04) | (delta.norm(dim=-1) < 0.07 * d))
        remove.update(idx[i] for i in duplicate.any(1).nonzero().flatten().tolist())
    new = [p for j, p in enumerate(extra_poses) if j not in remove]
    return list(poses) + new, dict(
        base=len(poses),
        extra=len(extra_poses),
        added=len(new),
        duplicates=len(remove),
        new_labels=len(more.keys() - before.keys()),
    )
