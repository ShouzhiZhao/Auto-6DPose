"""Learned, permutation-equivariant scoring of an entire SE(3) hypothesis set.

All observations are computed from the given camera rig, CAD and network
features. No object IDs,
query indices, camera indices or external hand-selected winners are inputs.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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
    return dict(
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
