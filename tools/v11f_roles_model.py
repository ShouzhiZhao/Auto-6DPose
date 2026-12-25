"""Coverage-preserving CAD role augmentation for V11-F training only.

Roles are assigned after canonical CAD/image encoding and reused by every
camera, every solver step and the pointwise targets. No new parameters.
All random choices depend only on the immutable request draw, never a label.
"""

from __future__ import annotations
from types import FunctionType
import torch
from torch.nn import functional as F

from pose6d import v11f as base, v11f_pose as solver, v11f_match as matching

ROLES = ((0, 512), (512, 768), (768, 1024))
# At most 3/16, 1/4, 1/4 are replaced in an augmented request.
CAP = (96, 64, 64)
N = 4096


def seed(draw):
    # SplitMix64 avoids synchronization with rank, view-count, color dropout
    # and the repeating template phase. The draw is globally unique per request.
    mask = (1 << 64) - 1
    z = (int(draw) + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def active(draw):
    return bool(seed(draw) >> 63)


def _covered(old, owner, new, size):
    # Each sample can always fall back on its former cell's new representative.
    # Bound the two order statistics used by the interpolated 95th percentile,
    # and the worst distance. Independent cells may reject swaps in parallel.
    ordered = old.sort().values
    lo, hi = (N - 1) * 95 // 100, ((N - 1) * 95 + 99) // 100
    fail = (
        (new > ordered[-1])
        | ((old <= ordered[lo]) & (new > ordered[lo]))
        | ((old <= ordered[hi]) & (new > ordered[hi]))
    )
    bad = owner.new_zeros(size)
    bad.scatter_reduce_(0, owner, fail.long(), reduce="amax")
    return bad == 0


@torch.no_grad()
def role_indices(x, draw):
    """Return slot -> original surface index (one disjoint matching).

    Eligible pairs must be close on the actual surface, share the normal
    direction and stay in both tangent planes. A pair is accepted only when
    it passes the geometry test at both endpoints. Global ID uniqueness is
    enforced by mutual maximum edge priority and reciprocal swaps.
    """
    points = x["points"][0].float()
    dev = points.device
    ids = torch.arange(N, device=dev)
    if not active(draw):
        return ids
    if points.shape != (N, 3) or x["normals"].shape != (1, N, 3):
        raise ValueError("Wrong CAD bank")
    gen = torch.Generator(device=dev).manual_seed(seed(draw) & ((1 << 63) - 1))
    with torch.autocast(dev.type, enabled=False):
        p = (points - points.mean(0)) / x["diameter"].float().reshape(()).clamp_min(
            1.0e-7
        )
        n = F.normalize(x["normals"][0].float(), dim=-1)
        # Only 4096 x 1024. Do not change the full 4096-point surface graph.
        dist = torch.cdist(p, p[:1024], compute_mode="donot_use_mm_for_euclid_dist")
        old = []
        own = []
        for a, b in ROLES:
            local = dist[:, a:b].argmin(1)
            own.append(a + local)
            old.append((p - p[a + local]).norm(dim=-1))
        # Draw candidate edges from each disjoint role to later roles or
        # the context bank. Crossing roles exchanges BOTH physical identities.
        left = torch.cat(own)
        right = ids.repeat(len(ROLES))
        delta = p[left] - p[right]
        length = delta.norm(dim=-1)
        cosine = (n[left] * n[right]).sum(-1)
        tilt = torch.maximum(
            (delta * n[left]).sum(-1).abs(), (delta * n[right]).sum(-1).abs()
        )
        later = right >= ids.new_tensor([512, 768, 1024]).repeat_interleave(N)
        # Same physical patch, including near creases. Tighten the radius on
        # colored parts; visibility of sampled templates must not steer roles.
        textured = "texture" in x or "vertex_rgb" in x
        radius = 0.022 if textured else 0.032
        viable = (
            later
            & (length > 1.0e-7)
            & (length <= radius)
            & (cosine >= 0.94)
            & (tilt <= 0.24 * length)
        )
        # Prefer the nearest geometric alternatives but expose different points.
        weight = torch.rand(left.shape, generator=gen, device=dev)
        weight = weight - 0.15 * length / radius - 0.5 * (1 - cosine)
        weight = weight.masked_fill(~viable, -2.0)
        # Resolve ties deterministically by edge ID with integer reductions.
        tickets = ((weight + 3) * 1.0e6).long() * (len(left) + 1) + torch.arange(
            len(left), device=dev
        )
        tickets = tickets.masked_fill(~viable, 0)
        best = ids.new_zeros(N)
        best.scatter_reduce_(0, left, tickets, reduce="amax")
        best.scatter_reduce_(0, right, tickets, reduce="amax")
        hit = (tickets > 0) & (tickets == best[left]) & (tickets == best[right])
        mates = ids.new_zeros(N)
        mates.scatter_reduce_(0, left, (right + 1) * hit, reduce="amax")
        mates.scatter_reduce_(0, right, (left + 1) * hit, reduce="amax")
        swap = torch.where(mates > 0, mates - 1, ids)
        allowed = torch.ones(N, dtype=torch.bool, device=dev)
        for g, (a, b) in enumerate(ROLES):
            proposed = (p - p[swap[own[g]]]).norm(dim=-1)
            # Check both moved-vs-moved and moved-vs-original pairs. If
            # another slot later falls back, this bound still holds.
            original = dist[a:b, a:b].clone().fill_diagonal_(torch.inf)
            radius0 = original.amin(dim=1)
            lower = 0.70 * torch.maximum(radius0[:, None], radius0[None, :])
            alternative = swap[a:b]
            versus_base = dist[alternative, a:b].fill_diagonal_(torch.inf)
            q = p[alternative]
            versus_moved = torch.cdist(
                q, q, compute_mode="donot_use_mm_for_euclid_dist"
            ).fill_diagonal_(torch.inf)
            spread = ((versus_base >= lower) & (versus_moved >= lower)).all(dim=1)
            allowed[a:b] = _covered(old[g], own[g] - a, proposed, b - a) & spread
        valid = allowed & allowed[swap] & (ids != swap)
        for (a, b), limit in zip(ROLES, CAP):
            # Common priorities on cross-role pairs, independent per-role caps.
            chosen = best[a:b].masked_fill(~valid[a:b], -1).topk(limit).indices
            allowed[a:b] = False
            allowed[a + chosen] = True
        return torch.where(valid & allowed & allowed[swap], swap, ids)


def _local(fn, **bindings):
    """Resolve dependencies in a private namespace; module globals stay immutable."""
    if not set(bindings) <= set(fn.__code__.co_names):
        raise RuntimeError("Changed V11-F role contract")
    result = FunctionType(
        fn.__code__,
        {**fn.__globals__, **bindings},
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def _rig(x, features):
    g = solver._rig(x, features)
    roles = features["role_ids"]
    g["canonical_X"] = g["X"]
    for k in ("points", "n", "X"):
        g[k] = g[k].index_select(0, roles)
    return g


def _dedup(g, *args):
    return solver._dedup(dict(g, X=g["canonical_X"]), *args)


def _pose_loss(y, g, *args):
    # The assignment target uses g["points"] in proposal order. Full-set
    # MSSD/MSPD and closest symmetry decisions retain the canonical X order.
    return solver._loss(y, dict(g, X=g["canonical_X"]), *args)


_pose = _local(
    solver.pose,
    _rig=_rig,
    _verify=_local(solver._verify, _dedup=_dedup),
    _loss=_pose_loss,
)


def match_roles(bank, x, y, roles, *, slot=None):
    # Keep the same operators and checkpoint wrapping as the frozen backbone.
    # Surface and image encoding receive canonical coordinates and normals.
    # The peak search, attributes and targets receive the same role order.
    points = x["points"][0].float()
    normals = F.normalize(x["normals"][0].float(), dim=-1)
    d = x["diameter"].float().reshape(()).clamp_min(1.0e-6)
    pos = (points - points.mean(0)) / d
    subset = roles[:512]
    anchor_pos = pos.index_select(0, subset)
    anchor_n = normals.index_select(0, subset)

    def surface(m, templates, p, n, rgb, valid):
        if slot is not None and "surface" in slot:
            return slot["surface"]
        tokens, frac = matching._surface(m, templates, p, n, rgb, valid)
        result = tokens.index_select(0, roles), frac.index_select(0, roles)
        if slot is not None:
            slot["surface"] = result
        return result

    def orders(p, n):
        if slot is None:
            return matching._orders(anchor_pos, anchor_n)
        if "orders" not in slot:
            slot["orders"] = matching._orders(anchor_pos, anchor_n)
        return slot["orders"]

    def attributes(peaks, sensor, p, n, *rest):
        return matching._attributes(peaks, sensor, anchor_pos, anchor_n, *rest)

    def loss(out, target, p, *rest):
        return matching._loss(out, target, points.index_select(0, subset), *rest)

    call = _local(
        matching.match,
        _surface=surface,
        _orders=orders,
        _attributes=attributes,
        _loss=loss,
    )
    features = call(bank, x, y)
    features["role_ids"] = roles
    return features


class TrainingModel(base.V11Final):
    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        if not self.training:
            return super().forward(x, y, step=step, draw=draw, audit=audit)
        if (
            not x.keys() <= base.FIELDS
            or x["vertices"].shape[0] != 1
            or x["faces"].shape[0] != 1
        ):
            raise ValueError("Expected one unmodified V11-F input")
        if ("uv_map" in x) != ("texture" in x) or x["rgb"].size(-1) != x["rgb"].size(
            -2
        ):
            raise ValueError("Inconsistent mesh or crop")
        roles = role_indices(x, draw)
        if not active(draw):
            out = super().forward(x, y, step=step, draw=draw, audit=audit)
        else:
            temp = base.templates(
                x, True, phase=(draw // 7) % 3, drop_color=(draw * 7919 + 53) % 100 < 15
            )
            data = dict(
                x,
                point_rgb=temp.pop("point_rgb"),
                rgb_valid=temp.pop("rgb_valid"),
                templates=temp,
            )
            features = match_roles(self.bank, data, y, roles)
            out = _pose(self.bank, data, features, y, step=step)
            if y is not None:
                if features["stats"].keys() & out["stats"].keys():
                    raise ValueError("Duplicated metrics")
                front, back = features["loss"], out["loss"]
                out["loss"] = front + back
                out["stats"] = {
                    **features["stats"],
                    **out["stats"],
                    "pose_loss_total": back.detach(),
                    "rgb_fraction": data["rgb_valid"].mean(),
                }
                if audit:
                    out["branches"] = dict(
                        matching=front,
                        pose=back,
                        locations=features["uv"],
                        logit=features["logit"],
                    )
        if y is not None:
            diff = roles[:1024] != torch.arange(1024, device=roles.device)
            out["stats"].update(
                role_changed=diff.any().float(),
                role_p_changed=diff[:512].float().mean(),
                role_u_changed=diff[512:768].float().mean(),
                role_v_changed=diff[768:].float().mean(),
            )
        if audit:
            out["role_ids"] = roles
        return out


def load_model(device, payload=None):
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    if payload is not None:
        net.restore(payload)
    return net.to(device)
