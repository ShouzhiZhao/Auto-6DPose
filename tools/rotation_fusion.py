"""One-to-one agreement between two readouts of a single RGB-D frame.

Both inputs are already in camera coordinates. Lengths and symmetry offsets
are in millimetres. Only exact CAD symmetries may align orientation modes.
"""

from collections import defaultdict
from functools import lru_cache
import math

import torch

from .validation import require


@lru_cache(maxsize=32)
def _axes(points):
    """Bound displacements in both model and principal directions."""
    p = points.double()
    directions = torch.eye(3, device=p.device, dtype=p.dtype)
    if len(p) >= 4:
        centered = p - p.mean(0)
        basis = torch.linalg.eigh(centered.T @ centered).eigenvectors
        directions = torch.cat((directions, basis), dim=1)
    proj = p @ directions
    extent = (proj.amax(0) - proj.amin(0)).clamp_min(1e-6)
    return directions / extent


def _relative(R, pos, n, c, group, d):
    """Place each extra pose in the closest equivalent frame of each base."""
    a, b = group[:, :3, :3], group[:, :3, 3]
    # Conjugate the full transform by translation to the CAD centre.
    rr = R[n:, None] @ a
    pp = pos[n:, None] + (R[n:, None] @ (a @ c + b - c)[..., None]).squeeze(-1)
    angular = (6 - 2 * (R[:n].flatten(1) @ rr.reshape(-1, 9).T)).clamp_min(0)
    diff = pos[:n, None, None] - pp[None]
    squared = (diff / d).square().sum(-1)
    value = squared + (0.35**2 / 3) * angular.reshape_as(squared)
    cost, k = value.min(-1)
    j = torch.arange(len(rr), device=R.device)[None]
    return cost.sqrt(), rr[j, k], pp[j, k]


def _interpolate(A, B, w):
    """Shortest SO(3) arc for already aligned small rotations."""
    rel = A.mT @ B
    skew = 0.5 * (rel - rel.mT)
    sin = skew.square().sum((-1, -2)).mul(0.5).sqrt()
    cos = 0.5 * (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    theta = torch.atan2(sin, cos) / math.pi
    scale = w / torch.sinc(theta)
    x = scale * torch.sinc(theta * w)
    y = 0.5 * (scale * torch.sinc(theta * w * 0.5)).square()
    return A + (A @ (x[:, None, None] * skew + y[:, None, None] * (skew @ skew)))


def _unique(items):
    """Order equal distances by confidence, then geometry, never list order."""
    keys = {}
    for j, r in enumerate(items):
        k = (r["obj_id"], tuple(r["R"]), tuple(r["t"]))
        require(
            len(k[1]) == 9
            and len(k[2]) == 3
            and 0 <= r["score"] <= 1
            and all(map(math.isfinite, k[1] + k[2]))
            and k[2][2] > 0,
            "Invalid pose",
        )
        if k not in keys or items[keys[k]]["score"] < r["score"]:
            keys[k] = j
    groups = defaultdict(list)
    for k in sorted(keys, key=lambda k: (-items[keys[k]]["score"], k)):
        groups[k[0]].append(keys[k])
    return groups


def _confident(cost):
    """A nearly tied neighbour in a crowded bin is unsafe for averaging."""
    if cost.size(1) == 1:
        return torch.isfinite(cost[:, 0])
    a, b = cost.topk(2, dim=1, largest=False).values.unbind(1)
    return a < 0.8 * b


def _assign(base, extra, cad, S):
    p, _, c, *_ = cad
    d = cad[-1]
    n = len(base)
    items = base + extra
    dev = p.device
    c = c.double()
    R = torch.tensor([v["R"] for v in items], device=dev, dtype=torch.float64).reshape(
        -1, 3, 3
    )
    t = R.new_tensor([v["t"] for v in items])
    q = R.new_tensor([v["score"] for v in items])
    pos = t + R @ c
    error, r2, p2 = _relative(R, pos, n, c, S.to(R), d)
    delta = p2 - pos[:n, None]
    gap = delta.norm(dim=-1) / d
    axes = _axes(p)
    # Test along the thin axes in *both* poses, even at almost equal depths.
    da = ((R[:n, None].mT @ delta[..., None]).squeeze(-1) @ axes).abs()
    db = ((r2.mT @ delta[..., None]).squeeze(-1) @ axes).abs()
    width = torch.maximum(da, db).amax(-1)
    site = (gap < 0.12) & (width < 0.35)
    nearby = site & (gap < 0.06) & (error < 0.065)
    cost = error.masked_fill(~nearby, torch.inf)
    i = torch.arange(n, device=dev)
    j = cost.argmin(1)
    mutual = (cost.argmin(0)[j] == i) & _confident(cost) & _confident(cost.T)[j]
    i, j = i[mutual], j[mutual]
    # Each observation contributes once. The first branch already combines
    # two rolls. Its score supplies twice the precision of a single roll at
    # equal confidence. Taper toward the better pose at the edge of the gate.
    left, right = q[i], q[n + j]
    agreement = (1 + (error[i, j] / 0.035).square()).reciprocal()
    a, b = 2 * left.square(), right.square()
    w = b / (a + b).clamp_min(1.0e-16)
    w = torch.where(b > a, 1 - (1 - w) * agreement, w * agreement)
    rot = _interpolate(R[i], r2[i, j], w)
    shift = pos[i] + w[:, None] * (p2[i, j] - pos[i]) - rot @ c
    anchor = torch.maximum(left, (2.0 / 3.0) * right)
    score = anchor + 0.5 * (1 - anchor) * torch.minimum(left, right) * agreement
    ok = shift[:, 2] > 0
    merged = torch.cat(
        (i[:, None], j[:, None], score[:, None], rot.flatten(1), shift), 1
    )
    pairs = merged[ok].tolist()
    # A competing orientation is retained at reduced confidence. It may
    # outrank a poor base pose only on its own strength. Never lower the base
    # score merely because the same input yielded an incompatible rotation.
    prior = site.double().mul(q[:n, None]).amax(0)
    solo = (2.0 / 3.0) * q[n:]
    conflict = site.any(0)
    replace = conflict & (solo > prior)
    solo = torch.where(conflict & ~replace, solo * 0.25, solo)
    independent = torch.stack((solo, nearby.any(0), conflict, replace), 1).tolist()
    return pairs, independent


@torch.inference_mode()
def fuse(base, extra, bank):
    """Fuse lists of final detections from one frame, in original-camera mm."""
    keys = {(r["scene_id"], r["im_id"]) for items in (base, extra) for r in items}
    require(len(keys) <= 1, "Expected a single camera observation")
    left, right = _unique(base), _unique(extra)
    output = {i: base[i] for ids in left.values() for i in ids}
    added = {}
    matched = alternatives = replaced = 0
    for label, js in right.items():
        ids = left.get(label, [])
        if not ids:
            for j in js:
                added[j] = dict(extra[j], score=extra[j]["score"] * (2.0 / 3.0))
            continue
        cad, S, _ = bank.cad(label)
        pairs, support = _assign([base[i] for i in ids], [extra[j] for j in js], cad, S)
        matched += len(pairs)
        for u, _, score, *pose in pairs:
            i = ids[int(u)]
            output[i] = dict(base[i], R=pose[:9], t=pose[9:], score=score)
        for j, (score, same, conflict, won) in zip(js, support, strict=True):
            if same:
                continue
            added[j] = dict(extra[j], score=score)
            alternatives += int(conflict)
            replaced += int(won)
    final = [output[i] for i in sorted(output)] + [added[j] for j in sorted(added)]
    return final, dict(
        total=len(final),
        matched=matched,
        base=len(base),
        extra=len(extra),
        added=len(added),
        duplicates=len(base) + len(extra) - len(final) - matched,
        alternatives=alternatives,
        replaced=replaced,
    )
