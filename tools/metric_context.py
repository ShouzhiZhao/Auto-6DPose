"""High-resolution candidate comparison and metric residual conditioning."""

import torch
from torch import nn
from torch.nn import functional as F
from pose6d.rendering import render_poses
from . import pose_ranker as prev

WIDTH = 640
HEADS = 10


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.dense = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )

    def forward(self, x, bias=None):
        b, n = x.shape[:2]
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, n, 3, HEADS, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else bias.to(q.dtype)
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.dense(x)


class CandidateContext(nn.Module):
    """Re-examine all survivors with native mask/depth cues and learned features."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32))
        self.patch = prev.mlp(48, 128, 128)
        self.weight = nn.Linear(128, 4)
        self.sensor = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 384))
        self.location = nn.Linear(128 + 384 + 16 + 5, WIDTH)
        self.views = Block()
        self.rel = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        self.hidden = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, WIDTH))
        self.merge = nn.Linear(WIDTH * 2 + 32, WIDTH)
        self.distance = prev.mlp(4, 96, HEADS)
        self.compare = nn.ModuleList(Block() for _ in range(4))
        self.read = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, 8)
        )
        nn.init.normal_(self.read[-1].weight, std=0.00025)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, x, o, fine, hidden, camera):
        keep = o["valid"]
        d = x["diameter"].float().reshape(()).clamp_min(1.0e-6)
        with torch.autocast(device_type=keep.device.type, enabled=False):
            with torch.no_grad():
                # The higher resolution observation is independent of the original
                # 96px verifier. Batch the render to limit the eight-camera peak.
                values = []
                v = x["K"].shape[1]
                for r, t in zip(
                    o["R"].split(128 // v), o["t"].split(128 // v), strict=True
                ):
                    z = render_poses(x, r, t, 192)
                    values.append(prev.comparison_maps(x, z, d))
                obs = torch.cat(values)
                pair = prev.relation(x, o["R"], o["centroid"], d)
                prior = torch.cat(
                    [
                        o["bop_logits"].sigmoid().flatten(1),
                        o["p_hit"][:, None],
                        o["visible_score"][:, None],
                    ],
                    1,
                )
            aux = torch.cat(
                [
                    o["outline"],
                    o["view_support"][..., None],
                    o["camera_trust"][..., None],
                ],
                -1,
            ).float()
            p2 = (
                F.adaptive_avg_pool2d(fine.float(), (12, 12)).flatten(2).transpose(1, 2)
            )
        pixels = self.detail(p2)
        h = len(keep)
        patch = self.patch(torch.cat([obs, pixels[None].expand(h, -1, -1, -1)], -1))
        w = self.weight(patch).float().softmax(2)
        local = (patch.reshape(h, v, 144, 4, 32) * w[..., None]).sum(2).flatten(-2)
        token = self.location(
            torch.cat([local, self.sensor(camera), obs.mean(2), aux], -1)
        )
        token = self.views(token)
        relevance = self.rel(token).float().squeeze(-1)
        weight = relevance.softmax(1)[..., None]
        mean = (weight * token).sum(1)
        var = (weight * (token - mean[:, None]).square()).sum(1)
        feature = self.hidden(hidden) + self.merge(torch.cat((mean, var, prior), -1))
        bias = (
            self.distance(pair)
            .permute(2, 0, 1)[None]
            .float()
            .masked_fill(~keep[None, None, None, :], -1e4)
        )
        feature = feature.masked_fill(~keep[:, None], 0.0)[None]
        for layer in self.compare:
            feature = layer(feature, bias).masked_fill(~keep[None, :, None], 0.0)
        residual = self.read(feature[0]).float()
        with torch.autocast(device_type=keep.device.type, enabled=False):
            rank = o["ranking_logit"].detach() + 2.5 * torch.tanh(residual[:, 0])
            hit = o["quality_logit"].detach() + residual[:, 1]
            curve = (
                o["bop_logits"].detach()
                * torch.exp(0.5 * residual[:, 2:5, None].tanh())
                + residual[:, 5:8, None]
            )
            new = prev.select(
                o,
                (
                    rank,
                    hit,
                    curve,
                    o["visible_score"].clamp(1e-6, 1 - 1e-6).logit(),
                    relevance,
                ),
            )
            del new["visible_score"]
            return new, feature[0], relevance


def pool_cells(local, weights, ids):
    """Sum each cell in a fixed order. Avoid unordered CUDA scatter_add."""
    cells = torch.arange(16, device=ids.device)
    membership = (ids[..., None, :] == cells[:, None]).double()
    values = torch.cat((weights[..., None], local * weights[..., None]), -1)
    totals = (membership @ values.double()).float()
    count = totals[..., 0]
    return count, totals[..., 1:] / count.clamp_min(1.0)[..., None]


class MetricContext(nn.Module):
    """Four-by-four spatial cells per camera, jointly attending across the rig.

    Each of six relinearizations uses the same network. Cross-camera evidence
    alters the local robust weights and the predicted subpixel correction.
    """

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(64 + 5, WIDTH)
        self.position = nn.Linear(2, WIDTH)
        self.condition = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.blocks = nn.ModuleList(Block() for _ in range(5))
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 128))
        nn.init.normal_(self.output[-1].weight, std=0.0005)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, local, w, uv, side, hypothesis, metadata):
        """Pool spatial cells in a fixed reduction order."""
        h, v, n, c = local.shape
        ij = ((uv + 0.5) * (4.0 / side)).floor().long().clamp(0, 3)
        ids = ij[..., 0] + 4 * ij[..., 1]
        count, pooled = pool_cells(local, w, ids)
        coord = torch.arange(16, device=w.device)
        pos = torch.stack((coord % 4, coord // 4), 1).float() / 1.5 - 1.0
        tag = metadata[:, :, None].expand(h, v, 16, 5)
        value = self.input(torch.cat((pooled, tag), dim=-1))
        value = (
            value
            + self.position(pos)[None, None]
            + self.condition(hypothesis)[:, None, None]
        )
        seen = (count > 0.001).flatten(1)
        bias = (~seen[:, None, None, :]).float() * -1.0e4
        value = value.flatten(1, 2)
        for layer in self.blocks:
            value = layer(value, bias)
        updates = self.output(value).reshape(h, v, 16, 128).float()
        gain, offset = updates.chunk(2, dim=-1)
        ix = ids[..., None].expand(-1, -1, -1, c)
        return local * (
            1.0 + 0.25 * torch.tanh(gain.gather(2, ix))
        ) + 0.25 * torch.tanh(offset.gather(2, ix))
