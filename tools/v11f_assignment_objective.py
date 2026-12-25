"""Training-only, parameter-free objectives for the assignment continuation.

All decisions are computed by the unmodified inference operators. The two
additional location terms see scores BEFORE the hard local selection. Their
targets use one common object symmetry for the entire camera bundle.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F
from pose6d import v11_peak as peak, v11f_match as matching
from . import v11f_dual128_pose as dual
from .v11f_roles_model import _local

P4_WEIGHT = 0.05
P2_WEIGHT = 0.025
RANK_WEIGHT = 0.06
GUARD_WEIGHT = 0.10


class SupervisedPeaks(peak.PeakMatcher):
    """Keep the exact forward and parameter layout. Capture no data across calls."""

    def _p4(self, *args):
        if not self.training:
            return super()._p4(*args)
        cells = {}

        def choose(scores, xy, support):
            cells["p4_candidates"] = scores, xy, support
            return peak._mode(scores, xy, support)

        result = _local(peak.PeakMatcher._p4, _mode=choose)(self, *args)
        return {**result, **cells}

    def _p2(self, *args):
        if not self.training:
            return super()._p2(*args)
        cells = {}

        def moments(scores, xy, support, floor):
            cells["p2_candidates"] = scores, xy, support
            return peak._subpixel(scores, xy, support, floor)

        result = _local(peak.PeakMatcher._p2, _subpixel=moments)(self, *args)
        return {**result, **cells}


@torch.no_grad()
def targets(x, y, f):
    """Select the whole-object MAP representative of the existing matching loss."""
    mask = (
        (x["mask"][0] > 0.5)
        & x["pixel_valid"][0].bool()
        & x["view_valid"].reshape(-1, 1, 1, 1)
    )
    d = x["diameter"].float().reshape(()).clamp_min(1e-6)
    gt = matching._targets(y, x["points"][0, f["role_ids"][:512]].float(), mask, d)
    if gt["available"].size(0) == 1:
        return gt["uv"][0], gt["available"][0]
    a, b, c = matching._coarse_loss(f["peaks"], gt, y)
    p4, p2, rel, cov, local, idx, _ = matching._local_loss(f, gt)
    depth, multi = matching._geometry_loss(
        f, gt, local, idx, d, x["view_to_ref"][0].float()
    )
    cost = (
        a
        + b
        + 0.25 * c
        + 0.4 * p4
        + 0.6 * p2
        + 0.2 * rel
        + 0.2 * cov
        + 0.3 * (depth + multi)
    )
    sym = cost.masked_fill(~y["sym_valid"].flatten().bool(), torch.inf).argmin().view(1)
    return tuple(gt[k].index_select(0, sym)[0] for k in ("uv", "available"))


def spatial_loss(candidates, centres, live, truth, available, stride):
    """Bilinear label over valid cells in the nearest available window.

    Do not turn a missed crop, masked pixel, or a missing anchor into a
    positive at the boundary. Preserve the previous null/visibility losses.
    """
    scores, xy, ok = candidates
    with torch.no_grad():
        dist = (
            (centres - truth[..., None, :]).abs().amax(-1).masked_fill(~live, torch.inf)
        )
        radius, idx = dist.min(-1)
        v = torch.arange(len(idx), device=idx.device)[:, None]
        a = torch.arange(idx.size(1), device=idx.device)[None]
        coords = xy[v, a, idx].float()
        if stride == 4:
            coords = coords * 4 + 3.5
        keep = ok[v, a, idx]
        weight = (1 - (coords - truth[..., None, :]).abs() / stride).clamp_min(0).prod(
            -1
        ) * keep
        total = weight.sum(-1)
        active = available & (radius <= (8 if stride == 4 else 4)) & (total > 1e-5)
        target = weight / total.clamp_min(1e-5)[..., None]
    logp = scores[v, a, idx].float().masked_fill(~keep, -1e4).log_softmax(-1)
    return dual._masked(-(target * logp).sum(-1), active), active.float().sum()


def add_spatial(x, y, f):
    p = f["peaks"]
    with torch.autocast(x["rgb"].device.type, enabled=False):
        uv, ok = targets(x, y, f)
        p4, n4 = spatial_loss(
            p.pop("p4_candidates"), p["uv32"], p["valid32"], uv, ok, 4
        )
        p2, n2 = spatial_loss(p.pop("p2_candidates"), p["uv8"], p["valid8"], uv, ok, 1)
        extra = P4_WEIGHT * p4 + P2_WEIGHT * p2
        f["loss"] = f["loss"] + extra
        f["stats"].update(
            match_loss=f["loss"].detach(),
            local_spatial_p4=p4.detach(),
            local_spatial_p2=p2.detach(),
            local_spatial_loss=extra.detach(),
            local_spatial_available=ok.float().sum(),
            local_spatial_p4_count=n4,
            local_spatial_p2_count=n2,
        )


def hard_rank(logits, live, correct):
    """Pre-NMS rank protection, only for sets containing both outcomes."""
    pos = live & correct
    neg = live & ~correct
    best = logits.masked_fill(~pos, -1e4).amax()
    bad = logits.masked_fill(~neg, -1e4).topk(min(5, logits.numel())).indices
    return dual._masked(F.softplus(logits[bad] - best), neg[bad] & pos.any())


def protect(cost, correct, valid):
    """Preserve a good previous state, without rewarding a worse start."""
    was_good = correct[:-1] & valid[None]
    return dual._masked(F.relu(cost[1:] - cost[:-1].detach()), was_good)


def training_loss(
    y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
):
    """Reuse the existing geometric error computation and its symmetry minima."""
    recorded = {}

    def geometry(*args):
        result = dual.geometric_errors(*args)
        recorded.update(result)
        return result

    value, stats = _local(dual._loss, geometric_errors=geometry)(
        y,
        g,
        features,
        probs.supervision,
        seed,
        initial,
        states,
        trials,
        pre,
        out,
        teacher_factor,
    )
    # The dual128 stage starts after teacher expiry. The stack contains
    # 64 seed poses followed by initialization, 3 accepted states, 3 trials.
    n = dual.HYP

    def trajectory(field):
        return recorded[field][dual.A : dual.A + 4 * n].reshape(4, n)

    usable = y["positive"].bool().reshape(()) & g["mask"].any()
    good = (trajectory("mssd_m") < 0.1 * g["d"]) & (trajectory("mspd_px") < 10) & usable
    hard = hard_rank(out["quality_logit"], out["raw_valid"], good[-1])
    guard = protect(trajectory("G"), good, initial[2])
    rank_term = RANK_WEIGHT * hard
    guard_term = GUARD_WEIGHT * guard
    gated = features["valid"].any((1, 2)) & (g["w"] <= 1e-4)
    stats.update(
        rank_hard=hard.detach(),
        rank_hard_loss=rank_term.detach(),
        refine_guard_loss=guard_term.detach(),
        assignment_gated=gated.any().float(),
    )
    return value + rank_term + guard_term, stats
