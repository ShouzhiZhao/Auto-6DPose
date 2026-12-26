"""Two orientations of the *same* observed crop, one common metric frame.

Never exchange scores or geometry between images, instances or different
proposals. The same symmetry and quality rules apply to every input CAD.
"""

from collections import defaultdict
import numpy as np
import torch
from .validation import require


def half_turn(request):
    """Rotate about the optical axis, without resampling or inventing a view."""
    h, w = request["rgb"].shape[-2:]
    k = request["K"]
    require(
        tuple(k.shape) == (1, 1, 3, 3) and request["rgb"].shape[1] == 1,
        "Single calibrated camera required",
    )
    pixels = k.new_tensor([[-1.0, 0.0, w - 1], [0.0, -1.0, h - 1], [0.0, 0.0, 1.0]])
    roll = k.new_tensor([-1.0, -1.0, 1.0])
    out = dict(request)
    for name in ("rgb", "pixel_valid", "mask", "depth"):
        if name in request:
            out[name] = request[name].flip((-1, -2))
    out["K"] = (pixels @ k) * roll
    if "image_to_crop" in request:
        a = request["image_to_crop"]
        out["image_to_crop"] = pixels.to(a) @ a
    # The rotated camera is its own reference. The CAD stays in object coordinates.
    return out


def _agreement(r, t, q, opposite, S, d):
    """Best witness under any supplied rigid symmetry, including its shift.

    r,t are [B,H,3,3] and [B,H,3] in the physical camera, t in metres.
    The other crop contributes at most one vote, irrespective of multiplicity.
    """
    R, T, Q = opposite
    a = R[:, :, None] @ S[None, None, :, :3, :3]
    b = T[:, :, None] + (R[:, :, None] @ S[None, None, :, :3, 3:]).squeeze(-1) * 0.001
    a = a.flatten(1, 2).flatten(-2)
    b = b.flatten(1, 2)
    w = Q.repeat_interleave(len(S), dim=1)
    cos = ((r.flatten(-2) @ a.mT) - 1).mul(0.5).clamp(-1, 1)
    # Normalized translation and chordal angular distances. Off-axis rotational
    # symmetry cannot be tested with orientation alone.
    delta = (t[:, :, None] - b[:, None]).square().sum(-1) / (d * 0.001) ** 2
    agreement = (1 + delta / 0.04**2 + (1 - cos) / 0.0125).reciprocal()
    return (agreement * w[:, None]).amax(-1) * q.gt(0)


def _merge(batch, S, d):
    r, t, valid, q, rank, hit, sel = batch
    n = valid.shape[0]
    safe = valid[..., None]
    r = torch.where(safe[..., None], r, torch.eye(3, device=r.device))
    t = torch.where(safe, t, 0.0)
    q = torch.where(valid, q, 0.0).clamp(0, 1)
    hit = torch.where(valid, hit, 0.0).clamp(0, 1)
    rank = rank.masked_fill(~valid, -1e4)
    best = rank.amax(-1, keepdim=True)
    # Ranking logits are trained within a set. Compare relative logits, not
    # the absolute offsets of the two forwards.
    preference = ((rank - best) / 2).clamp(-12, 0).exp() * valid
    strength = q * (0.75 + 0.25 * preference)
    witness = strength * (0.84 + 0.16 * hit)

    # Keep a bounded number of candidates from either side of the comparison.
    def other(j):
        idx = witness[:, j].argsort(dim=1, descending=True, stable=True)[:, :12]
        rows = torch.arange(n, device=r.device)[:, None]
        return (r[rows, j, idx], t[rows, j, idx], witness[rows, j, idx])

    support = torch.stack(
        [_agreement(r[:, j], t[:, j], q[:, j], other(1 - j), S, d) for j in range(2)], 1
    )
    merit = (0.72 * q + 0.16 * hit + 0.12 * preference) * (
        0.74 + 0.26 * preference
    ) + 0.27 * support
    # Dampen uncorroborated quality modestly. Never assign a score to padding.
    quality = q * (0.86 + 0.14 * support)
    merit = merit.masked_fill(~valid, -torch.inf)
    # Retain 64 modes from each orientation. Reserve both original winners
    # and the highest agreement-adjusted mode of each forward.
    original = (torch.arange(128, device=r.device) == sel[..., None]) & valid
    priority = merit.masked_fill(original, torch.inf)
    ids = priority.argsort(dim=-1, descending=True, stable=True)[..., :64]
    rows = torch.arange(n, device=r.device)[:, None, None]
    views = torch.arange(2, device=r.device)[None, :, None]

    def take(v):
        return v[rows, views, ids].flatten(1, 2)

    live = take(valid)
    final = take(merit)
    j = final.argmax(1)
    j = torch.where(live.any(1), j, -1)
    return dict(
        mode_R=take(r),
        mode_t=take(t),
        mode_valid=live,
        mode_probs=take(quality),
        selected_mode=j,
    )


@torch.inference_mode()
def combine(primary, flipped, rows, assets, dev):
    """Return a 128-slot verification packet. Camera coordinates are in metres."""
    n = len(rows)
    ids = np.array([r["id"] for r in rows], dtype="i8")
    require(
        n > 0
        and np.array_equal(ids, primary["idx"])
        and np.array_equal(ids, flipped["idx"]),
        "Mismatched mask identity",
    )

    def fields(name):
        return torch.stack(
            [torch.as_tensor(x[name], device=dev) for x in (primary, flipped)], dim=1
        )

    r, t, valid, q, rank, hit, sel = [
        fields(k)
        for k in (
            "mode_R",
            "mode_t",
            "mode_valid",
            "mode_probs",
            "ranking_logit",
            "p_hit",
            "selected_mode",
        )
    ]
    require(
        r.shape == (n, 2, 128, 3, 3)
        and t.shape == (n, 2, 128, 3)
        and valid.shape == rank.shape == q.shape == hit.shape == (n, 2, 128)
        and sel.shape == (n, 2)
        and valid.dtype == torch.bool,
        "Invalid dual prediction",
    )
    # Rotate from the rolled camera back to the observed physical camera.
    r[:, 1, :, :2, :].neg_()
    t[:, 1, :, :2].neg_()
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["oid"]].append(i)
    out = dict(
        mode_R=torch.empty_like(r[:, 0]),
        mode_t=torch.empty_like(t[:, 0]),
        mode_valid=torch.empty_like(valid[:, 0]),
        mode_probs=torch.empty_like(q[:, 0]),
        selected_mode=torch.empty_like(sel[:, 0]),
    )
    for oid, g in groups.items():
        cad, S, _ = assets.cad(oid)
        bound = max(1, min(24, 2048 // len(S)))
        for start in range(0, len(g), bound):
            index = torch.tensor(g[start : start + bound], device=r.device)
            b = [v.index_select(0, index) for v in (r, t, valid, q, rank, hit, sel)]
            values = _merge(b, S.float(), cad[-1])
            for k, v in values.items():
                out[k].index_copy_(0, index, v)
    result = {k: v.cpu().numpy() for k, v in out.items()}
    answer = result["selected_mode"]
    require(np.all((answer >= 0) == result["mode_valid"].any(1)), "Missing selection")
    return dict(result, idx=ids), dict(
        requests=n,
        flipped_won=int((answer >= 64).sum()),
        extra_valid=int(((primary["selected_mode"] < 0) & (answer >= 0)).sum()),
    )


def surface_points(points, faces, size=32768):
    """Sample metric triangle area, independently of tessellation density.

    Rebuild unit face normals from winding. Vertex attributes may have arbitrary
    length, smoothing or seam conventions and never define ICP plane weights.
    """
    xyz = np.asarray(points, dtype=np.float64)
    tri = xyz[np.asarray(faces, dtype=np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a = np.linalg.norm(n, axis=1)
    live = a > 1.0e-10
    tri, n, a = tri[live], n[live], a[live]
    require(size > 0 and len(a) > 0 and np.isfinite(a).all(), "Empty or invalid mesh")
    centre = (xyz.min(0) + xyz.max(0)) * 0.5
    if np.sum(n * (tri[:, 0] - centre)) < 0:
        n = -n
    cdf = np.cumsum(a)
    choice = np.searchsorted(cdf, (np.arange(size) + 0.5) * (cdf[-1] / size))
    vertices = tri[choice]
    # A stratified sample for triangle choice, followed by independent
    # uniform barycentric samples. No RNG state is shared with the network.
    rng = np.random.Generator(np.random.PCG64(90317))
    u, v = rng.random((2, size, 1))
    s = np.sqrt(u)
    p = (1 - s) * vertices[:, 0] + s * ((1 - v) * vertices[:, 1] + v * vertices[:, 2])
    return p, n[choice] / a[choice, None]


class Surfaces:
    """Replace only the geometric fit's private search index."""

    def __init__(self, db):
        self.inner = db
        self.frame = db.frame
        self.info = db.info
        self.cache = {}

    def cad(self, oid):
        if oid not in self.cache:
            from .surface_icp import Surface

            cad, S, _ = self.inner.cad(oid)
            points, normals = surface_points(cad[0].cpu().numpy(), cad[1].cpu().numpy())
            self.cache[oid] = cad, S, Surface(points, normals, device=cad[0].device)
        return self.cache[oid]
