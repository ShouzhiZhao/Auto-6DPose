"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import torch
from . import v11v_tless as base

def _overlap(mask):
    # A strided occupancy map is sufficient for finding plausible competitors.
    x = mask[:, ::3, ::3].flatten(1).float()
    inter = x @ x.mT
    count = x.sum(1)
    return inter / (count[:, None] + count[None] - inter).clamp_min(1), inter


def _pairs(model, depth, sigma, identity):
    """Overlap must survive occlusion, not just the amodal projections."""
    fg = model > 0
    same_layer = fg & (depth > 0) & ((depth - model).abs() < 3.0 * sigma)
    shape, _ = _overlap(fg)
    support, mass = _overlap(same_layer)
    w = ((shape - 0.38) / 0.32).clamp(0, 1)
    w *= ((support - 0.30) / 0.36).clamp(0, 1)
    w *= ((mass - 6) / 24).clamp(0, 1)
    i, j = torch.where(torch.triu((w > 0) & (identity[:, None] != identity[None]), 1))
    return i, j, w[i, j]


def _geometry(model, depth, sigma):
    """Build occlusion-aware evidence in mm, shared by every pair in a frame."""
    fg = model > 0
    seen = fg & (depth > 0)
    residual = depth - model
    # Dampen the effect of a common depth offset. Limit compensation so an
    # incompatible object cannot be explained by sliding it along the ray.
    close = seen & (residual.abs() < 2.5 * sigma)
    weight = close / (1 + (residual / sigma).square())
    bias = base._sum(weight * residual) / (base._sum(weight) + 96)
    z = model + 0.65 * bias.clamp(-2, 2)[:, None, None]
    diff = (depth - z) / sigma
    fit = 1 / (1 + diff.square())
    free = ((diff - 1.6) / 2.0).clamp(0, 1)
    # A measurement in front of a hypothesized surface may be an occluder.
    # Free space *behind* a predicted foreground pixel contradicts that CAD.
    visible = seen * ((diff + 3.0) / 1.75).clamp(0, 1)
    lo = -base._max(-model)
    near_side = (lo == 0) | (base._max(model) - model > 1.8 * sigma)
    rim = fg & near_side
    support = base._max(close.float())
    return z, fit, free, visible, rim.float() * support


def _boundary(depth, edges, sigma):
    # The near side of a measured discontinuity gives stronger evidence than
    # an unregistered texture edge. Missing depth never creates a jump.
    jump = (base._max(depth[None])[0] - depth) / sigma
    near = ((jump - 1.2) / 2.8).clamp(0, 1) * (depth > 0)
    sharp = torch.maximum(near, 0.72 * base._max(near[None])[0])
    return torch.maximum(sharp, 0.72 * edges)


def _margin(i, j, fg, sigma, boundary, fields):
    """A positive margin supports i. Compare only where two renders disagree."""
    z, fit, free, visible, rim = fields
    a, b = fg[i], fg[j]
    ma, mb = visible[i], visible[j]
    qa, qb = fit[i], fit[j]
    fa, fb = free[i], free[j]
    ra, rb = rim[i], rim[j]

    # Two predictions on the same ray. If both are behind an obstacle the
    # pixel has no vote. Reduce weight at silhouette registration boundaries.
    dz = (z[i] - z[j]).abs() / sigma
    common = (a & b) * torch.maximum(ma, mb)
    w = common * ((dz - 0.4) / 1.5).clamp(0, 1)
    w *= 1.0 - 0.55 * torch.maximum(ra, rb)
    difference = ((qa - qb) - 0.7 * (fa - fb)).clamp(-1, 1)
    surface = base._sum(w * difference) / (base._sum(w) + 80)

    # Exclusive projected pixels. An occupied patch can explain a protrusion
    # while a free ray may support a real opening in the alternative design.
    wa = ma * (~b) * (1 - 0.62 * ra)
    wb = mb * (~a) * (1 - 0.62 * rb)
    va = 0.67 * qa - 0.95 * fa
    vb = 0.67 * qb - 0.95 * fb
    outline = base._sum(wa * va - wb * vb) / (base._sum(wa + wb) + 68)

    # Cancel coincident rims. Keep silhouette and internal feature edges
    # which have measured foreground support in a one-pixel neighbourhood.
    # A nearby foreground occluder or a sensor hole can itself trace an
    # apparent rim. Require measured support inside the differing region.
    witnessed = base._max(((wa + wb + w) > 0.08).float(), 2)
    ea = ra * (1 - base._max(rb)) * witnessed
    eb = rb * (1 - base._max(ra)) * witnessed
    edge = base._sum((ea - eb) * (boundary - 0.48)) / (base._sum(ea + eb) + 28)
    return 1.35 * surface + 1.05 * outline + 1.45 * edge


def _adjust(model, depth, edges, identity, prior):
    """Compare a frame in bounded GPU batches, preserving low-evidence rows."""
    sigma = (1.1 + depth * 0.0025).clamp(2, 6)
    i, j, gate = _pairs(model, depth, sigma, identity)
    if i.numel() == 0:
        return prior
    fields = _geometry(model, depth, sigma)
    boundary = _boundary(depth, edges, sigma)
    fg = model > 0
    margin = torch.cat(
        [
            _margin(a, b, fg, sigma, boundary, fields)
            for a, b in zip(i.split(8), j.split(8), strict=True)
        ]
    )
    # A tie carries no information. A stronger competing interpretation
    # depresses a score more than a weaker rival can raise it. Maxima prevent
    # repeated similar CADs from contributing the same evidence many times.
    strength = gate * torch.tanh(2.25 * (margin.abs() - 0.028).clamp_min(0))
    winner = torch.where(margin >= 0, i, j)
    loser = torch.where(margin >= 0, j, i)
    supported = (prior / (prior + 0.055)).float()
    up = torch.zeros_like(supported)
    down = torch.zeros_like(supported)
    up.scatter_reduce_(0, winner, strength * supported[loser], reduce="amax")
    down.scatter_reduce_(0, loser, strength * supported[winner], reduce="amax")
    change = (0.44 * up - 1.65 * down).to(prior.dtype)
    new = prior / (prior + (1 - prior) * torch.exp(-change))
    return torch.where(change == 0, prior, new)
