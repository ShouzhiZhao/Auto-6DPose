"""V11s learned, permutation-equivariant scoring of an entire SE(3) hypothesis set.

All observations are computed from the given camera rig, CAD and network
features. Supervision is only consulted after prediction. No object IDs,
query indices, camera indices or external hand-selected winners are inputs.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from .v11z_vsd import visible_targets


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def rim(m):
    return F.max_pool2d(m, 3, 1, 1) + F.max_pool2d(-m, 3, 1, 1)


@torch.no_grad()
def comparison_maps(x, z, d):
    """Local measurements on the actual crop, in the same frame as each raster.

    A missing range has its own indicator. Geometry outside the crop and
    measured free space are distinct. Pool sufficient statistics per patch
    before concatenating to keep peak memory bounded for eight-camera rigs.
    """
    h, v, n, w = z.shape
    if n != w or n % 12:
        raise ValueError("Unexpected verifier raster size")
    size = (n, n)

    def resize(key, mode):
        return F.interpolate(x[key][0].float(), size, mode=mode)[:, 0][None]

    valid = resize("pixel_valid", "area") > 0.99
    fg = (resize("mask", "area") > 0.5) & valid
    depth = (
        resize("depth", "nearest-exact") if "depth" in x else z.new_zeros((1, v, n, w))
    )
    has = depth.isfinite() & (depth > 0.02) & valid
    depth = depth.masked_fill(~has, 0.0)
    live = (z > 0) & z.isfinite() & valid
    measured = live & has
    both = live & fg
    sil = live.float()
    m = fg.float()
    obs_edge = rim(m) * valid
    est_edge = rim(sil) * valid
    diff = (z - depth).masked_fill(~measured, 0.0)
    gap = diff / d

    def tiles(a):
        return F.avg_pool2d(a.float(), n // 12, n // 12).expand(h, v, 12, 12)

    fields = [
        tiles(valid),
        tiles(m),
        tiles(sil),
        tiles(both),
        tiles(has),
        tiles(has & fg),
        tiles(measured),
        tiles(measured & fg),
        tiles(obs_edge),
        tiles(est_edge),
        tiles(est_edge * F.max_pool2d(obs_edge, 3, 1, 1)),
        tiles(obs_edge * F.max_pool2d(est_edge, 3, 1, 1)),
        tiles((gap * 20).tanh()),
        tiles((diff * 200).tanh()),
        tiles(measured / (1 + (diff / 0.003).square())),
        tiles(measured / (1 + (gap / 0.05).square())),
    ]
    return torch.stack(fields, -1).flatten(2, 3)


@torch.no_grad()
def relation(x, R, u, d):
    """Distance between poses in model space, reduced over explicit symmetries."""
    p = x["points"][0].float()
    center = p.mean(0)
    X = (p - center) / d
    cov = X.T @ X / len(X)
    sym = x.get("symmetries")
    identity = torch.eye(4, device=R.device)[None]
    if sym is None:
        sym = identity
    else:
        sym = sym.reshape(-1, 4, 4).float()
        if "sym_valid" in x:
            sym = sym[x["sym_valid"].reshape(-1).bool()]
        sym = torch.cat((identity, sym))
    R = R.float()
    u = u.float()
    shift = (u[:, None] - u[None]).norm(dim=-1)
    rms = torch.full_like(shift, torch.inf)
    origin = u - R @ center
    for block in sym.split(16):
        r = R[:, None] @ block[None, :, :3, :3]
        ref = origin[:, None] + (r @ center) + block[None, :, :3, 3] @ R.mT
        a = R[:, None, None] - r[None]
        dist = ((u[:, None, None] - ref[None]) / d).square().sum(-1)
        dist = dist + ((a @ cov) * a).sum((-1, -2))
        rms = torch.minimum(rms, dist.amin(-1))
    rms = rms.clamp_min(0).sqrt()
    return (
        torch.stack(
            (
                torch.log1p(shift / d),
                torch.log1p(shift * 1000),
                torch.log1p(rms * 20),
                torch.log1p(rms * d * 1000),
            ),
            dim=-1,
        )
        .nan_to_num()
        .clamp(0, 10)
    )


class Compare(nn.Module):
    def __init__(self, width=256, heads=8):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), mlp(width, width * 3, width))

    def forward(self, tokens, bias):
        q, k, v = (
            self.qkv(tokens)
            .reshape(len(tokens), 3, self.heads, -1)
            .permute(1, 2, 0, 3)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = tokens + self.out(y.transpose(0, 1).flatten(1))
        return x + self.ff(x)


class NeuralPoseRanker(nn.Module):
    """Learn patch importance, camera reliability and relative pose preferences."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32))
        self.patch = mlp(32 + 16, 96, 96)
        self.local_gate = nn.Linear(96, 4)
        self.camera = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 96))
        self.fuse = mlp(96 + 96 + 16 + 5, 256, 192)
        self.camera_gate = nn.Sequential(nn.LayerNorm(192), mlp(192, 96, 1))
        self.set_token = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256))
        self.pose = mlp(192 * 2 + 32, 384, 256)
        self.distance = mlp(4, 48, 8)
        self.blocks = nn.ModuleList(Compare() for _ in range(3))
        self.readout = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 9)
        )
        # Near-identity transition to the pretrained verifier, yet all hidden
        # layers receive gradients on the very first backward pass.
        nn.init.normal_(self.readout[-1].weight, std=0.0005)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x, out, hidden, cameras, p8, z, view_priors):
        device = z.device
        h, v = z.shape[:2]
        with torch.autocast(device.type, enabled=False):
            d = x["diameter"].float().reshape(()).clamp_min(1e-6)
            obs = comparison_maps(x, z.float(), d)
            pair = relation(x, out["R"], out["centroid"], d)
            image = (
                F.adaptive_avg_pool2d(p8.float(), (12, 12)).flatten(2).transpose(1, 2)
            )
            aux = torch.cat(
                [
                    out["outline"].float(),
                    out["view_support"].float()[..., None],
                    view_priors.float().reshape(1, v, 1).expand(h, -1, -1),
                ],
                -1,
            )
            base = out["quality_logit"].float()
            bins = out["bop_logits"].float()
            # The original logits remain an independently supervised baseline.
            old = torch.cat(
                [
                    bins.sigmoid().flatten(1),
                    base[:, None].sigmoid(),
                    torch.log1p(d * 1000).expand(h, 1) / 8,
                ],
                dim=-1,
            ).detach()
        image = self.image(image)
        patches = self.patch(torch.cat([obs, image[None].expand(h, -1, -1, -1)], -1))
        attention = self.local_gate(patches).float().softmax(2)
        local = (
            (patches.reshape(h, v, 144, 4, 24) * attention[..., None]).sum(2).flatten(2)
        )
        feature = self.fuse(
            torch.cat([local, self.camera(cameras), obs.mean(2), aux], dim=-1)
        )
        cam = self.camera_gate(feature).float().squeeze(-1)
        # View count does not multiply the magnitude of the learned vote.
        weights = cam.softmax(1)[..., None]
        pooled = (weights * feature).sum(1)
        variation = (weights * (feature - pooled[:, None]).square()).sum(1)
        tokens = self.set_token(hidden) + self.pose(
            torch.cat([pooled, variation, old], dim=1)
        )
        # Exclude rejected hypotheses from the K/V set. An empty set has a
        # finite attention result but carries no pose or ranking supervision.
        kept = out["valid"]
        bias = self.distance(pair).permute(2, 0, 1).float()
        bias = bias.masked_fill(~kept[None, None, :], -1.0e4)
        tokens = tokens.masked_fill(~kept[:, None], 0)
        for block in self.blocks:
            tokens = block(tokens, bias).masked_fill(~kept[:, None], 0)
        change = self.readout(tokens).float()
        with torch.autocast(device.type, enabled=False):
            priority = base.detach() + change[:, 0]
            hit = base.detach() + change[:, 1]
            # A positive scale and shared intercept per curve preserve the
            # order of the ten nested acceptance events.
            scale = (change[:, 2:5].tanh() * 0.7).exp()[..., None]
            adjusted = bins.detach() * scale + change[:, 5:8, None]
            return priority, hit, adjusted, change[:, 8], cam


def select(out, prediction):
    """Preserve feasibility, NMS, and the original pose tensors for paired evaluation."""
    rank, hit, curve, visible, camera = prediction
    mask = out["valid"]
    rank = rank.masked_fill(~mask, -1.0e4)
    selected = rank.argmax()
    probs = curve.sigmoid() * mask[:, None, None]
    quality = probs[:, (0, 2)].mean((1, 2))
    result = {
        f"legacy_{k}": out[k]
        for k in (
            "selected",
            "score",
            "p_hit",
            "quality_logit",
            "ranking_logit",
            "bop_logits",
            "bop25_mm_score",
        )
    }
    return dict(
        **result,
        selected=selected,
        ranking_logit=rank,
        quality_logit=hit,
        bop_logits=curve,
        p_hit=hit.sigmoid() * mask,
        threshold_prob=probs,
        score=quality,
        bop25_mm_score=probs[:, 1].mean(-1),
        mode_probs=rank.masked_fill(~mask, -1.0e4).softmax(0) * mask,
        visible_score=visible.sigmoid() * mask,
        camera_trust=camera.sigmoid() * mask[:, None],
    )


def masked(x, valid):
    return x.masked_fill(~valid, 0).sum() / valid.float().sum().clamp_min(1.0)


def objective(y, x, out, prediction, z, errors):
    """Calibrate confidence separately from the choice among several good poses."""
    rank, hit, curve, visible, camera = prediction
    live = out["valid"]
    win = out["selected"]
    old = out["legacy_selected"]
    with torch.no_grad():
        positive = y["positive"].bool().reshape(()) & x["mask"].bool().any()
        d = x["diameter"].float().reshape(()).clamp_min(1e-6)
        mssd, mspd = errors
        bins = torch.arange(1, 11, device=z.device, dtype=torch.float32)
        observed = torch.stack((mssd / (0.05 * d), mssd / 0.002, mspd / 5), dim=1)
        labels = (observed[..., None] < bins) & positive
        good = labels[:, 0, 1] & labels[:, 2, 1] & live
        fine = (mssd < 0.005) & positive & live
        vsd, known = visible_targets(x, y, z, d)
        ap = labels[:, (0, 2)].float().mean((1, 2))
        mm = labels[:, 1].float().mean(1)
        # A strict hit always beats a miss. Inside the hit set use finer
        # geometry, absolute precision and observable surface agreement.
        detail = (
            0.28 * ap
            + 0.35 * mm
            + 0.18 * fine.float()
            + 0.10 * known * vsd
            + 0.09 * torch.exp(-mssd / 0.004)
        )
        gain = 0.55 * good.float() + 0.45 * detail * positive
        delta = gain[:, None] - gain[None, :]
        best = gain.masked_fill(~live, -1.0).amax()
        contenders = live & (gain >= best - 0.03)
        high = rank.detach().masked_fill(~live, -1e4).topk(8).indices
        relevant = torch.zeros_like(live).scatter_(0, high, True)
        pairs = contenders[:, None] & live[None, :] & (delta > 0.012)
        weight = delta.clamp_min(0) * pairs * (0.15 + 0.85 * relevant[None, :])
        correct_view = y["view_valid"].float().reshape(1, -1)
    score = rank.masked_fill(~live, -1e4)
    logp = score.log_softmax(0)
    # No arbitrary winner inside an equivalent set, and no positive ranking
    # target on absent CADs.
    set_loss = -torch.logsumexp(logp.masked_fill(~good, -1e4), 0) * good.any()
    gaps = rank[:, None] - rank[None, :]
    contrast = F.softplus(0.5 * delta - gaps)
    pair = (weight * contrast).sum() / weight.sum().clamp_min(0.1)
    bce = F.binary_cross_entropy_with_logits
    hit_loss = masked(bce(hit, good.float(), reduction="none"), live)
    chosen_loss = bce(hit[win], good[win].float()) * live.any()
    calibration = masked(
        bce(curve, labels.float(), reduction="none").mean((1, 2)), live
    )
    surface = masked(bce(visible, vsd, reduction="none"), live & known)
    view = masked(
        bce(camera, correct_view.expand_as(camera), reduction="none").mean(1),
        live & positive,
    )
    value = (
        0.20 * set_loss
        + 0.25 * pair
        + 0.12 * hit_loss
        + 0.08 * chosen_loss
        + 0.14 * calibration
        + 0.04 * surface
        + 0.05 * view
    )
    with torch.no_grad():
        stats = dict(
            rank_loss=value,
            rank_set=set_loss,
            rank_pair=pair,
            rank_hit=hit_loss,
            rank_ordinal=calibration,
            rank_camera=view,
            rank_surface=surface,
            rank_visible=known,
            rank_pairs=pairs.sum(),
            rank_legacy_top1=good[old],
            rank_legacy_fine=fine[old],
            rank_win=good[win] & ~good[old],
            rank_loss_case=~good[win] & good[old],
            rank_gain5=fine[win] & ~fine[old],
            rank_drop5=~fine[win] & fine[old],
            rank_changed=(win != old) & live.any(),
            rank_brier=(hit[win].sigmoid() - good[win].float()).square() * live.any(),
            rank_legacy_brier=(out["legacy_p_hit"][old] - good[old].float()).square()
            * live.any(),
            rank_selected_mm=torch.where(live[win] & positive, mssd[win] * 1000, 0.0),
            rank_legacy_mm=torch.where(live[old] & positive, mssd[old] * 1000, 0.0),
            top1=good[win],
            fine_selected=fine[win],
            fine_multiview=fine[win] & (len(y["R"]) > 1),
            mssd_mm=torch.where(live[win] & positive, mssd[win] * 1000, 0.0),
            mssd_rel=torch.where(live[win] & positive, mssd[win] / d, 0.0),
            mspd640=torch.where(live[win] & positive, mspd[win], 0.0),
            winner_brier=(hit[win].sigmoid() - good[win].float()).square() * live.any(),
            winner_bce=chosen_loss,
        )
    return value, {k: t.detach().float().reshape(()) for k, t in stats.items()}
