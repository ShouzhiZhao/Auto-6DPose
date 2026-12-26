"""Single or calibrated multi-view RGB pose estimation, in the original reference camera."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from pose6d.rendering import render_poses
from tools.validation import require
from . import camera


def pixel_support(x, r, t, side=160):
    """Measure visible-mask agreement and observed intensity edges for every camera."""
    camera.check(x)
    return _pixel_support(x, r, t, side)


def _pixel_support(x, r, t, side=160):
    def at(key):
        return F.interpolate(x[key][0].float(), size=(side, side), mode="area")

    sil = (render_poses(x, r, t, side) > 0).float()
    m = at("mask")[None, :, 0]
    valid = (at("pixel_valid")[None, :, 0] > 0.99).float()

    def pool(a):
        return F.max_pool2d(a, 3, 1, 1)

    def rim(a):
        return (pool(a) + pool(-a)) * valid

    def mass(a):
        return (a * valid).sum((-2, -1)).clamp_min(1)

    def ratio(a, b, denominator=None):
        if denominator is None:
            denominator = mass(a)
        return (a * b * valid).sum((-2, -1)) / denominator

    a, b = rim(sil), rim((m > 0.5).float())
    # The model may be occluded. Penalize missing observed pixels more than
    # model pixels outside the visible instance mask.
    rec = ratio(m, sil)
    precision = ratio(sil, m)
    edge_mass = mass(a)
    boundary = ratio(a, pool(b), edge_mass)
    reverse = ratio(b, pool(a))
    gray = at("rgb").mean(1)[None]
    contrast = (pool(gray) + pool(-gray)) * valid
    field = pool((contrast / (contrast + 0.075)).clamp(0, 1))
    evidence = ratio(a, field, edge_mass)
    fit = (
        0.32 * rec
        + 0.19 * precision
        + 0.21 * boundary
        + 0.14 * reverse
        + 0.14 * evidence
    )
    return fit.clamp(0, 1)


def robust(support):
    if support.shape[-1] == 1:
        return support[:, 0]
    z = support.sort(dim=-1, descending=True).values
    if z.shape[-1] == 2:
        return 0.6 * z[:, 1] + 0.4 * z[:, 0]
    return 0.50 * z[:, 1] + 0.23 * z[:, 0] + 0.27 * z[:, 2:].mean(-1)


def cross_vote(x, r, t, weight, k):
    """Only count the strongest consistent mode in the other orientation once."""
    S = x["symmetries"][0].float()
    if "sym_valid" in x:
        S = S[x["sym_valid"][0].bool()]
    d = x["diameter"].reshape(()).float()
    b = r[k:, None] @ S[:, :3, :3]
    c = t[k:, None] + (r[k:, None] @ S[:, :3, 3:]).squeeze(-1)
    dist = (t[:k, None, None] - c[None]).square().sum(-1) / (d * 0.04) ** 2
    angle = (
        (1 - ((r[:k].flatten(1) @ b.reshape(-1, 9).T) - 1) * 0.5)
        .clamp_min(0)
        .view_as(dist)
    )
    aff = (1 + dist + angle / 0.0125).amin(-1).reciprocal()
    return torch.cat(((aff * weight[k:]).amax(1), (aff.T * weight[:k]).amax(1)))


def _pose_table(r, t, scores, strength, merit, quality, support, *extra):
    """One transfer for the floating fields of the small, per-request shortlist."""
    metrics = torch.stack((scores, strength, merit, quality, *extra), dim=1)
    return torch.cat((r.flatten(1), 1000 * t, metrics, support), dim=1).tolist()


def shortlist(x, y):
    """Return absolute-camera choices without relabeling instances or consulting GT."""
    camera.check(x)
    k = y["valid"].shape[-1]
    require(y["valid"].shape in ((1, k), (2, k)), "Expected one or two orientations")
    single = y["valid"].shape[0] == 1
    valid = y["valid"].flatten()
    if not bool(valid.any()):
        return []

    def flat(key):
        return y[key].flatten(0, 1)

    r, t = flat("R").float(), flat("t").float()
    valid = valid & r.isfinite().all((-2, -1)) & t.isfinite().all(1) & (t[:, 2] > 0.015)
    if not bool(valid.any()):
        return []
    r = torch.where(valid[:, None, None], r, torch.eye(3, device=r.device))
    t = torch.where(valid[:, None], t, t.new_tensor([0.0, 0.0, 100.0]))
    q = flat("q").float().masked_fill(~valid, 0).clamp(0, 1)
    hit = flat("hit").float().masked_fill(~valid, 0).clamp(0, 1)
    mm = flat("mm").float().masked_fill(~valid, 0).clamp(0, 1)
    logits = y["logit"].float().masked_fill(~valid.reshape_as(y["valid"]), -1.0e4)
    pref = ((logits - logits.amax(1, keepdim=True)) / 2).clamp(
        -20, 0
    ).exp().flatten() * valid
    support = _pixel_support(x, r, t)
    strong = robust(support)
    # Single-direction Fast has no second observation to corroborate a pose.
    vote = (
        torch.zeros_like(q)
        if single
        else cross_vote(x, r, t, q * (0.70 + 0.30 * pref), k)
    )
    prior = 0.40 * q + 0.18 * hit + 0.22 * pref + 0.20 * mm
    merit = (0.40 * prior + 0.43 * strong + 0.17 * vote).masked_fill(~valid, -torch.inf)
    # Keep several alternatives until the RGB and measured-surface checks are complete.
    order = merit.argsort(descending=True, stable=True)
    rows = []
    scores = q * (0.18 + 0.82 * strong).square()
    if not single:
        scores = scores * (0.78 + 0.22 * vote)
    # Gather on the host after two small transfers. Keep model slot IDs integral
    # and avoid CUDA's dynamic, synchronizing boolean-index allocation.
    table = _pose_table(r, t, scores, strong, merit, q, support, vote, hit)
    order, slots, live = torch.stack((order, flat("ids").long(), valid)).tolist()
    for j in order:
        if not live[j]:
            continue
        row = table[j]
        score, fit, value, quality, witness, confidence = row[12:18]
        rows.append(
            dict(
                R=row[:9],
                t=row[9:12],
                score=score,
                fit=fit,
                merit=value,
                support=row[18:],
                quality=quality,
                witness=witness,
                hit=confidence,
                slot=slots[j],
                branch=j // k,
            )
        )
        if single:
            # The external depth term can add up to 0.23 merit. For a clear
            # leader keep just that pose, otherwise refine at most two.
            if len(rows) == 2:
                if support.shape[1] == 1 and rows[0]["merit"] - rows[1]["merit"] > 0.23:
                    rows.pop()
                break
        elif len(rows) == 4:
            break
    return rows


def recenter(x, y, point):
    """Recheck the rotations around a corroborated stereo center in the local camera.
    Only used when both orientations lack a well-projected, plausible translation.
    """
    r = y["R"].flatten(0, 1)
    valid = y["valid"].flatten() & r.isfinite().all((-1, -2))
    # Compute the valid indices once and share them across all gathers.
    ids = torch.where(valid)[0]
    if ids.numel() == 0:
        return []
    v = x["vertices"][0]
    center = (v.amin(0) + v.amax(0)) * 0.5
    r = r.index_select(0, ids)
    t = r.new_tensor(point)[None] * 0.001 - r @ center
    score = pixel_support(x, r, t)
    quality = y["q"].flatten().index_select(0, ids)
    strength = robust(score)
    merit = 0.35 * quality + 0.65 * strength
    order = merit.argsort(descending=True, stable=True)
    slots = y["ids"].flatten().long().index_select(0, ids)
    second = score.topk(2, dim=1).values[:, -1]
    scores = 0.55 * quality * strength.square()
    table = _pose_table(r, t, scores, strength, merit, quality, score, second)
    order, ids, slots = torch.stack((order, ids, slots)).tolist()
    result = []
    # The two-camera test follows the top-four limit. Do not backfill rejects.
    for j in order[:4]:
        row = table[j]
        value, fit, rank, confidence, second = row[12:17]
        if second < 0.4:
            continue
        result.append(
            dict(
                R=row[:9],
                t=row[9:12],
                score=value,
                merit=rank,
                fit=fit,
                support=row[17:],
                quality=confidence,
                branch=ids[j] // y["valid"].shape[-1],
                slot=slots[j],
                recentered=True,
            )
        )
    return result
