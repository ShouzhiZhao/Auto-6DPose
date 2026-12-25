"""Single-view CAD-to-image multimodal matcher for the V11 design study.

The first two axes of per-anchor outputs are (flattened views, CAD anchors).
P8 cells are flattened row-major. Coordinates are (x,y) in pixels on the
input crop, with integer pixel centres. Selection is discrete. Gathered
scores, the within-peak correction, and its covariance retain gradients.
No GT, class ID, depth or pose is consumed here.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_INVALID = -1e4


def _feature(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cin, 1), nn.GELU(), nn.Conv2d(cin, cout, 1))


def _null():
    return nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))


def _xy(i, width):
    return torch.stack([i % width, i // width], -1)


def _index(x, idx):
    # x: [B,A,K,...], idx: [B,A,L].
    ext = x.shape[3:]
    return x.gather(2, idx.reshape(*idx.shape, *([1] * len(ext))).expand(*idx.shape, *ext))


def _keys(x):
    return F.normalize(x.float().flatten(2).transpose(1, 2), dim=-1, eps=1e-4)


def _dual(logits, valid, row_null, col_null):
    """Two conditional distributions, each with a learnable unmatched event.

    Correct the dustbin logit for the number of alternatives so that copying
    all entries does not mechanically increase the visible probability.
    """
    logits = logits.masked_fill(~valid[:, None], _INVALID)
    row_null = row_null + valid.sum(-1, keepdim=True).clamp_min(1).float().log()
    col_null = col_null + math.log(logits.size(1))
    a = F.log_softmax(torch.cat((logits, row_null[..., None]), 2), dim=2)
    p = F.log_softmax(torch.cat((logits, col_null[:, None]), 1), dim=1)
    visible = (logits.logsumexp(-1) - row_null).masked_fill(~valid.any(-1, keepdim=True), _INVALID)
    return dict(
        logits_p8=logits,
        valid_p8=valid,
        logp_p8=a[..., :-1],
        null_logp=a[..., -1],
        reverse_logp_p8=p[:, :-1],
        reverse_null_logp=p[:, -1],
        visibility_logit=visible,
        visibility=visible.sigmoid(),
    )


@torch.no_grad()
def _coarse_peaks(score, valid, h, w):
    """Greedy 3x3 NMS on P8. Invalidate padding when there are fewer than 32 peaks."""
    remain = score.masked_fill(~valid[:, None], -torch.inf)
    offsets = torch.arange(-1, 2, device=score.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    dx, dy = dx.flatten(), dy.flatten()
    peaks, live = [], []
    for _ in range(32):
        val, idx = remain.max(-1, keepdim=True)
        peaks.append(idx)
        live.append(val.isfinite())
        y = (idx // w + dy).clamp(0, h - 1)
        x = (idx % w + dx).clamp(0, w - 1)
        remain.scatter_(-1, y * w + x, -torch.inf)
    return torch.cat(peaks, -1), torch.cat(live, -1)


@torch.no_grad()
def _refined_peaks(score, uv, valid):
    """After P4, enforce separation between all retained refinement windows."""
    remain = score.masked_fill(~valid, -torch.inf)
    peaks, live = [], []
    for _ in range(8):
        val, idx = remain.max(-1, keepdim=True)
        peaks.append(idx)
        live.append(val.isfinite())
        close = (uv - _index(uv, idx)).abs().amax(-1) <= 8
        remain.masked_fill_(close, -torch.inf)
    return torch.cat(peaks, -1), torch.cat(live, -1)


def _correlate(bank, idx, query, temp):
    """Gather only requested points. Bound the temporary [B,A,k,n,C] block."""
    batch = torch.arange(len(bank), device=idx.device)[:, None, None, None]
    f = bank[batch, idx]
    return (f * query[:, :, None, None]).sum(-1) * temp


def _local(bank, idx, query, temp, chunk):
    parts = []
    for a in range(0, query.size(1), chunk):
        args = (bank, idx[:, a : a + chunk], query[:, a : a + chunk], temp)
        if torch.is_grad_enabled() and (bank.requires_grad or query.requires_grad):
            parts.append(
                checkpoint(_correlate, *args, use_reentrant=False, preserve_rng_state=False)
            )
        else:
            parts.append(_correlate(*args))
    return torch.cat(parts, dim=1)


def _mode(scores, coords, ok):
    """Pick one lobe, never a spatial expectation over the search window."""
    z = scores.masked_fill(~ok, _INVALID)
    ids = z.argmax(-1, keepdim=True)
    loc = coords.gather(-2, ids[..., None].expand(*ids.shape, 2)).squeeze(-2)
    return loc, z


def _strength(z, ok):
    return z.logsumexp(-1) - ok.sum(-1).float().clamp_min(1).log()


def _subpixel(logits, xy, allowed, floor):
    """Subpixel moments in a single native-pixel neighbourhood, in pixel units."""
    mode, z = _mode(logits, xy, allowed)
    delta = xy - mode[..., None, :]
    local = allowed & (delta.abs().amax(-1) <= 1)
    valid = local.any(-1)
    z = z.masked_fill(~local, _INVALID)
    p = z.softmax(-1) * local
    offset = (p[..., None] * delta).sum(-2)
    # A single winner owns its pixel, including at a hole or thin silhouette.
    # This smooth bound also keeps the rounded estimate on a real foreground pixel.
    shift = 0.499 * torch.tanh(offset / 0.499)
    residual = delta - shift[..., None, :]
    cov = residual.transpose(-2, -1) @ (p[..., None] * residual)
    cov = cov + torch.eye(2, device=xy.device, dtype=cov.dtype) * (floor**2)
    uv = (mode + shift).masked_fill(~valid[..., None], 0.0)
    return uv, cov, _strength(z, local).masked_fill(~valid, _INVALID), valid


class PeakMatcher(nn.Module):
    """Global dual-normalized P8 search, P4 rescore, and independent P2 peaks.

    Inputs: anchor [B,A,768], p8/p4/p2 [B,256/128/96,H/s,W/s], mask [B,1,H,W].
    logits_p8, logp_p8 and reverse_logp_p8 are [B,A,H/8*W/8]. Their two
    respective unmatched events are null_logp [B,A], reverse_null_logp [B,N].
    uv32 are P8 centres, uv4_32 their 32 P4 winners, uv8 the retained P4
    centres. uv, cov and score use [B,A,8] with 2 or 2x2 extra axes for
    positions and covariances. Ignore slots where the corresponding valid
    flag is false. visibility is a coarse match prediction, not a pose score.
    """

    def __init__(self, *, chunk_size=64, sigma_floor=0.25):
        super().__init__()
        if not isinstance(chunk_size, int) or chunk_size < 1 or not 0 < sigma_floor <= 4:
            raise ValueError("Invalid anchor chunk size or pixel uncertainty floor")
        self.chunk_size = chunk_size
        self.sigma_floor = float(sigma_floor)
        self.anchor = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 1536), nn.GELU(), nn.Linear(1536, 256)
        )
        self.img8 = _feature(256, 128)
        self.img4 = _feature(128, 64)
        self.img2 = _feature(96, 64)
        self.anchor_null = _null()
        self.image_null = _null()
        self.log_scale = nn.Parameter(torch.full((3,), math.log(10.0)))
        # 5x5 samples on the P4 lattice and the 8x8 native pixel footprint of one coarse cell.
        self.register_buffer("stencil", _xy(torch.arange(25), 5) - 2, persistent=False)
        self.register_buffer("footprint", _xy(torch.arange(64), 8), persistent=False)

    def _global(self, q, k, valid, scale):
        context = (k * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[
            :, None, None
        ].clamp_min(1)
        row = self.anchor_null(torch.cat([q, context.expand_as(q)], -1)).squeeze(-1)
        col = self.image_null(torch.cat([k, q.mean(1, keepdim=True).expand_as(k)], -1)).squeeze(-1)
        return _dual((q @ k.mT) * scale, valid, row, col)

    def _p4(self, score, valid, h, w, k, q, scale, keep4):
        ids, valid32 = _coarse_peaks(score, valid, h, w)
        xy = _xy(ids, w)
        uv32 = xy.float() * 8 + 3.5
        # P4 cells have centres 1.5 + 4*i. A 2x2 average evaluates the exact
        # bilinear values at 3.5 + 4*i. Offset the P8 centre by {-8,...,8}.
        xy4 = 2 * xy[..., None, :] + self.stencil
        x, y = xy4.unbind(-1)
        h4, w4 = 2 * h - 1, 2 * w - 1
        inside = (x >= 0) & (x < w4) & (y >= 0) & (y < h4)
        idx4 = y.clamp(0, h4 - 1) * w4 + x.clamp(0, w4 - 1)
        batch = torch.arange(len(score), device=score.device)[:, None, None, None]
        support = inside & valid32[..., None] & keep4[batch, idx4]
        sim = _local(k, idx4, q, scale, self.chunk_size)
        valid32 = valid32 & support.any(-1)
        winner, z = _mode(sim, xy4, support)
        uv4 = winner.float() * 4 + 3.5
        s8 = score.gather(-1, ids)
        s4 = (s8 + _strength(z, support)).masked_fill(~valid32, _INVALID)
        pick, valid8 = _refined_peaks(s4, uv4, valid32)
        uv8 = _index(uv4, pick)
        return dict(
            uv32=uv32.masked_fill(~valid32[..., None], 0.0),
            valid32=valid32,
            score32=s4,
            coarse_score32=s8.masked_fill(~valid32, _INVALID),
            uv4_32=uv4.masked_fill(~valid32[..., None], 0.0),
            uv8=uv8.masked_fill(~valid8[..., None], 0.0),
            valid8=valid8,
            score8=s4.gather(-1, pick).masked_fill(~valid8, _INVALID),
        )

    def _p2(self, peaks, k, q, scale, mask):
        # The P2 feature map is bilinearly evaluated at every native pixel
        # centre in each P4 winner's 8x8 window. Windows never share a pixel.
        xy = (peaks["uv8"] - 3.5).round().long()[..., None, :] + self.footprint
        x, y = xy.unbind(-1)
        h, w = mask.shape[-2:]
        idx = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
        batch = torch.arange(len(mask), device=mask.device)[:, None, None, None]
        ok = peaks["valid8"][..., None] & mask.flatten(1)[batch, idx]
        sim = _local(k, idx, q, scale, self.chunk_size)
        uv, cov, local, valid = _subpixel(sim, xy.float(), ok, self.sigma_floor)
        return dict(
            uv=uv,
            cov=cov,
            valid=valid,
            score=(peaks["score8"] + local).masked_fill(~valid, _INVALID),
        )

    def forward(self, anchor, p8, p4, p2, mask):
        if (
            anchor.ndim != 3
            or anchor.size(-1) != 768
            or min(anchor.shape[:2]) < 1
            or mask.ndim != 4
        ):
            raise ValueError("Expected nonempty [B,A,768] anchors and a [B,1,H,W] mask")
        b, h, w = anchor.size(0), mask.size(-2), mask.size(-1)
        if mask.shape != (b, 1, h, w) or h % 8 or w % 8 or min(h, w) < 8:
            raise ValueError("Expected aligned masks with dimensions divisible by eight")
        for p, c, s in ((p8, 256, 8), (p4, 128, 4), (p2, 96, 2)):
            if p.shape != (b, c, h // s, w // s) or p.device != anchor.device:
                raise ValueError(f"Incorrect P{s} shape or device")
        if mask.device != anchor.device:
            raise ValueError("Mask and anchors must share a device")
        queries = self.anchor(anchor)
        image8, image4, image2 = self.img8(p8), self.img4(p4), self.img2(p2)
        with torch.autocast(anchor.device.type, enabled=False):
            live = mask > 0.5
            keep4 = F.max_pool2d(live.float(), 8, 4) > 0
            keep8 = keep4[..., ::2, ::2].flatten(1)
            q8, q4, q2 = [
                F.normalize(x.float(), dim=-1, eps=1e-4) for x in queries.split((128, 64, 64), -1)
            ]
            tau = self.log_scale.clamp(0, math.log(64.0)).exp()
            coarse = self._global(q8, _keys(image8), keep8, tau[0])
            paired = 0.5 * (coarse["logp_p8"] + coarse["reverse_logp_p8"])
            peaks = self._p4(
                paired,
                keep8,
                h // 8,
                w // 8,
                _keys(F.avg_pool2d(image4.float(), 2, 1)),
                q4,
                tau[1],
                keep4.flatten(1),
            )
            fine = self._p2(
                peaks,
                _keys(
                    F.interpolate(
                        image2.float(), scale_factor=2, mode="bilinear", align_corners=False
                    )
                ),
                q2,
                tau[2],
                live,
            )
            return {**coarse, **peaks, **fine}
