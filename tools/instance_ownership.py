"""Per-instance score suppression on already merged RGB-D detections.

Independent surfaces are preferred to repeated measurements of the same
instance. Input frames, CADs and pose translations are in millimetres.
"""

from __future__ import annotations
import math
from collections import defaultdict

import torch
from pose6d import rendering as render
from . import scene_verification as scene
from .rotation_fusion import _axes


def _ramp(x, lo, hi):
    return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


def _sites(R, center, diameter, axes):
    # Test along both sets of object axes. A small absolute separation can
    # still be an entire layer of a thin, possibly diagonal part.
    delta = center[None] - center[:, None]
    sep = (delta @ R @ axes).abs().amax(-1)
    width = torch.maximum(sep, sep.mT)
    gap = delta.norm(dim=-1) / diameter
    proximity = (1 - _ramp(gap, 0.055, 0.115)) * (1 - _ramp(width, 0.14, 0.32))
    return proximity, (gap > 0.20) | (width > 0.52)


def _support(depth, obs):
    # One fixed quarter of native rays shared by every pose. Compare model
    # depths on the same rays; never pool across a foreground boundary.
    sigma = (1.65 + 2.8e-6 * obs.square()).clamp(2.0, 7.0)
    delta = (obs - depth) / sigma
    exposed = (depth > 0) & (obs > 0) & (delta >= -3)
    inlier = exposed & (delta.abs() < 2.5)
    mass = inlier.sum((-2, -1))
    precision = mass / exposed.sum((-2, -1)).clamp_min(1)
    authority = _ramp(mass.float(), 20, 72) * _ramp(precision, 0.30, 0.64)
    return delta.flatten(1), inlier.flatten(1), mass, authority


def _overlap(delta, inlier, mass, leader, other):
    # Directional overlap prevents a large front mask suppressing a
    # candidate with substantial unexplained support behind it.
    def block(i, j):
        same = inlier[i] & inlier[j]
        gap = (delta[i] - delta[j]).abs()
        weight = (1.0 - _ramp(gap, 1.0, 2.2)) * same
        common = weight.sum(1)
        covered = common / mass[j].clamp_min(1)
        balanced = common / (mass[i].float() * mass[j]).clamp_min(1).sqrt()
        return (
            _ramp(common, 10, 30)
            * _ramp(covered, 0.38, 0.73)
            * _ramp(balanced, 0.33, 0.63)
        )

    return torch.cat(
        [block(i, j) for i, j in zip(leader.split(16), other.split(16), strict=True)]
    )


def _reduce(prior, near, independent, depth, obs):
    """Rows are already sorted in descending score. Preserve weak alternates."""
    delta, live, mass, authority = _support(depth, obs)
    authority = authority * _ramp(prior, 0.08, 0.28)
    reliable = authority > 0.25
    # Only suppress when there is a second actual site of the same CAD.
    # This avoids sacrificing orientation diversity in singleton scenes.
    competing = (independent & reliable[None, :]).any(1)
    potential = (near * authority[:, None] * competing[:, None]).triu(1)
    leader, other = torch.where(potential > 0.0)
    if not len(leader):
        return prior, 0
    strength = potential[leader, other] * _overlap(delta, live, mass, leader, other)
    claims = torch.zeros_like(near)
    claims[leader, other] = strength
    # An explained rival cannot in turn claim other observations.
    already = claims.amax(0) > 0.45
    claims = claims.masked_fill(already[:, None], 0.0)
    # Avoid double penalties on weak alternatives. Retain a finite floor
    # relative to the owner, and keep a stronger fallback for near ties.
    tied = _ramp(prior[None, :] / prior[:, None].clamp_min(1e-8), 0.38, 0.88)
    floor = prior[:, None] * (0.016 + 0.095 * tied)
    softened = torch.maximum(prior[None, :] * (1 - 0.96 * claims), floor)
    output = torch.minimum(prior, softened.amin(0))
    return output, int((claims > 0.5).sum())


@torch.inference_mode()
def apply(frame, db, poses):
    """Return a score-only copy with the same identities, order and cardinality."""
    out = [dict(g) for g in poses]
    stats = dict(total=len(poses), checked=0, groups=0, claims=0, changed=0)
    if not poses or frame[1] is None:
        return out, stats
    if len({(g["scene_id"], g["im_id"]) for g in poses}) != 1:
        raise ValueError("Mixed camera observations")
    if not all(math.isfinite(g["score"]) and 0 <= g["score"] <= 1 for g in poses):
        raise ValueError("Invalid confidence")
    grouped = defaultdict(list)
    for j, g in enumerate(poses):
        if g["score"] >= 0.004:
            grouped[g["obj_id"]].append(j)
    z, _, k = scene._sensor(frame)
    h, w = z.shape
    obs = z[::2, ::2]
    for oid, idx in grouped.items():
        if len(idx) < 3 or sum(poses[i]["score"] > 0.08 for i in idx) < 2:
            continue
        ids = sorted(
            idx,
            key=lambda i: (
                -poses[i]["score"],
                tuple(poses[i]["t"]),
                tuple(poses[i]["R"]),
            ),
        )[:192]
        p, f, c, *_, diameter = db.cad(oid)[0]
        R = k.new_tensor([poses[i]["R"] for i in ids]).reshape(-1, 3, 3)
        t = k.new_tensor([poses[i]["t"] for i in ids])
        q = k.new_tensor([poses[i]["score"] for i in ids])
        center = t + R @ c
        near, different = _sites(R, center, diameter, _axes(p).to(R))
        # A distant independent witness is required. Render it along with
        # the close pairs, even if it has no nearby rival itself.
        pair = (near.triu(1) > 0) & (q[:, None] > 0.08)
        if not pair.any():
            continue
        check = pair.any(1) | pair.any(0) | (q > 0.08)
        ix = torch.where(check)[0]
        depth = []
        step = max(1, min(12, 2_000_000 // len(p)))
        for j in ix.split(step):
            projected = render.project(p, R[j], t[j], k[None])
            Z = render.raster(projected, f, max(h, w))[0]
            depth.append(Z[:, :h:2, :w:2].contiguous())
        q_new, hits = _reduce(
            q[ix], near[ix][:, ix], different[ix][:, ix], torch.cat(depth), obs
        )
        stats["groups"] += 1
        stats["checked"] += len(ix)
        stats["claims"] += hits
        for j, v in zip(ix.tolist(), q_new.tolist(), strict=True):
            g = out[ids[j]]
            if not math.isfinite(v) or v < 0:
                raise ValueError("Invalid adjusted confidence")
            if v < g["score"] - 1e-7:
                g["score"] = v
                stats["changed"] += 1
    return out, stats
