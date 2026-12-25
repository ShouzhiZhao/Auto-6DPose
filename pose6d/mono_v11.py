"""Monocular metric seed with explicit reliability for a masked, calibrated crop.

All weights are newly initialized. Geometry and the instance silhouette provide
a metric baseline; a conditioned image pyramid predicts scale and local relief.
"""

import torch
from torch import nn
from torch.nn import functional as F

INPUT_KEYS = frozenset(("rgb", "mask", "K", "points", "normals", "diameter"))


def _validate(x):
    if set(x) != INPUT_KEYS:
        raise ValueError("Expected only rgb, mask, K, points, normals and diameter")
    rgb = x["rgb"]
    if rgb.ndim != 4 or not rgb.is_floating_point():
        raise ValueError("Expected floating RGB [B,3,H,W]")
    b, c, h, w = rgb.shape
    if not b or c != 3 or min(h, w) < 16 or h % 16 or w % 16:
        raise ValueError("Expected nonempty single frames with sides divisible by 16")
    if (
        x["mask"].shape != (b, 1, h, w)
        or x["K"].shape != (b, 3, 3)
        or x["points"].shape != (b, 2048, 3)
        or x["normals"].shape != (b, 2048, 3)
        or x["diameter"].shape != (b,)
    ):
        raise ValueError("Incompatible crop, calibration or 2048-point CAD")
    if any(v.device != rgb.device for v in x.values()):
        raise ValueError("All monocular inputs must share a device")
    m, K = x["mask"], x["K"]
    valid = (
        ((m >= 0) & (m <= 1)).all()
        & ((rgb >= 0) & (rgb <= 1)).all()
        & x["diameter"].isfinite().all()
        & (x["diameter"] > 0).all()
        & x["points"].isfinite().all()
        & x["normals"].isfinite().all()
        & K.isfinite().all()
        & (K[:, [0, 1], [0, 1]] > 0).all()
        & (K[:, 1, 0].abs() < 1e-5).all()
        & ((K[:, 2].float() - rgb.new_tensor([0.0, 0.0, 1.0])).abs() < 1e-5).all()
    )
    if not bool(valid):
        raise ValueError("Invalid RGB, mask, metric geometry or pinhole calibration")


def _prior(mask, K, diameter, points, normals):
    """Estimate the apparent diameter in normalized image-plane coordinates.

    On a filled disk with angular radius r both central variances are r²/4.
    For a narrow uniform line of length L only one variance is nonzero, L²/12.
    Combining the larger and smaller eigenvalues as 12*large + 4*small gives
    squared extent for either shape, without choosing unstable principal axes.
    """
    b, _, h, w = mask.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=mask.device, dtype=torch.float32),
        torch.arange(w, device=mask.device, dtype=torch.float32),
        indexing="ij",
    )
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    y = (yy[None] - K[:, 1, 2, None, None]) / fy[:, None, None]
    x = (xx[None] - K[:, 0, 2, None, None] - K[:, 0, 1, None, None] * y) / fx[:, None, None]
    rays = torch.stack((x, y), 1)
    mass = mask.sum((2, 3), keepdim=True)
    weight = mask / mass.clamp_min(1)
    mid = (weight * rays).sum((2, 3), keepdim=True)
    offset = rays - mid
    vx, vy = (weight * offset.square()).sum((2, 3)).unbind(1)
    cov = (weight[:, 0] * offset[:, 0] * offset[:, 1]).sum((1, 2))
    spread = vx + vy
    gap = ((vx - vy).square() + 4 * cov.square() + 1e-24).sqrt()
    crop = (w * h / (fx * fy)).sqrt()
    extent = (8 * spread + 4 * gap).sqrt()
    ratio = torch.where(mass.reshape(b) >= 4, extent / crop, 0.7).clamp(0.05, 1.8)
    prior = diameter / (crop * ratio)
    # No CAD file origin or arbitrary orientation enters these descriptors.
    local = (points - points.mean(1, keepdim=True)) / diameter[:, None, None]
    radius = local.norm(dim=-1)
    radial = (F.normalize(local, dim=-1, eps=1e-5) * F.normalize(normals, dim=-1, eps=1e-5)).sum(-1)
    eig = torch.linalg.eigvalsh(local.mT @ local / points.size(1))
    shape = torch.stack(
        [
            radius.mean(1),
            radius.std(1, correction=0),
            radius.amax(1),
            radial.mean(1),
            radial.std(1, correction=0),
        ],
        1,
    )
    border = mask[:, 0]
    edge = torch.stack(
        [
            border[:, 0].mean(1),
            border[:, -1].mean(1),
            border[:, :, 0].mean(1),
            border[:, :, -1].mean(1),
        ],
        1,
    )
    camera = torch.stack(
        [
            (fx / w).log(),
            (fy / h).log(),
            ratio,
            mask.mean((1, 2, 3)),
            (vx - vy) / spread.clamp_min(1e-8),
            2 * cov / spread.clamp_min(1e-8),
        ],
        1,
    )
    return (
        prior[:, None, None, None],
        rays,
        torch.cat([eig, shape, edge, camera, mid.flatten(1)], 1),
    )


def _block(cin, cout, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


class Mono(nn.Module):
    """Predict metric optical Z and foreground-supported reliability from RGB alone."""

    def __init__(self):
        super().__init__()
        self.stage2 = _block(6, 32, 5, 2)
        self.stage4 = _block(32, 64, 3, 2)
        self.stage8 = _block(64, 96, 3, 2)
        self.stage16 = _block(96, 128, 3, 2)
        self.spatial = nn.Sequential(_block(128, 128), _block(128, 128))
        self.geometry = nn.Sequential(
            nn.Linear(256 + 20, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 193)
        )
        self.up8 = _block(128 + 96, 96)
        self.up4 = _block(96 + 64, 64)
        self.up2 = _block(64 + 32, 32)
        self.output = nn.Sequential(nn.Conv2d(32, 8, 1), nn.PixelShuffle(2))
        for layer in (self.geometry[-1], self.output[0]):
            nn.init.normal_(layer.weight, std=0.002)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        _validate(x)
        rgb = x["rgb"]
        with torch.autocast(rgb.device.type, enabled=False):
            mask, d = x["mask"].float(), x["diameter"].float()
            prior, rays, stats = _prior(
                mask, x["K"].float(), d, x["points"].float(), x["normals"].float()
            )
            features = torch.cat([(2 * rgb.float() - 1) * (0.15 + 0.85 * mask), mask, rays], 1)
        x2 = self.stage2(features)
        x4 = self.stage4(x2)
        x8 = self.stage8(x4)
        x16 = self.stage16(x8)
        x16 = x16 + self.spatial(x16)
        coarse = F.avg_pool2d(mask, 16)
        mean = x16.float().mean((2, 3))
        roi = (x16.float() * coarse).sum((2, 3)) / coarse.sum((2, 3)).clamp_min(1)
        code = self.geometry(torch.cat([stats, mean, roi], 1)).float()
        scale, gain, bias = code.split([1, 96, 96], dim=1)

        def join(low, skip):
            return torch.cat(
                [
                    F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False),
                    skip,
                ],
                1,
            )

        local = self.up8(join(x16, x8))
        local = local * (1 + gain.tanh()[:, :, None, None]) + bias[:, :, None, None]
        detail = self.up4(join(local, x4))
        relief, logits = self.output(self.up2(join(detail, x2))).float().chunk(2, 1)
        with torch.autocast(rgb.device.type, enabled=False):
            center = prior * (1.4 * scale.tanh())[:, :, None, None].exp()
            z = center * torch.exp(
                relief.tanh() * torch.log1p(d[:, None, None, None] / center).clamp_max(0.8)
            )
            support = mask > 0
            return dict(
                depth=z * support,
                confidence=logits.sigmoid() * mask,
                z=z,
                prior_m=prior,
                confidence_logits=logits,
                support=support,
            )


def mono_loss(estimate, y):
    """Robust metric error plus calibration to detached errors, averaged per instance.

    Missing depths do not become negative reliability labels. Supported, valid
    measurements outside the annotated silhouette are confidence negatives.
    """
    z = estimate["z"]
    with torch.autocast(z.device.type, enabled=False):
        mask, gt = y["gt_mask"], y["gt_depth"].detach().float()
        mask = mask[:, None] if mask.ndim == 3 else mask
        gt = gt[:, None] if gt.ndim == 3 else gt
        d = y["diameter"].detach().float().reshape(-1)
        if (
            gt.shape != z.shape
            or mask.shape != z.shape
            or len(d) != len(z)
            or not bool(((d > 0) & d.isfinite()).all())
        ):
            raise ValueError("Expected aligned monocular labels and positive CAD diameter")
        valid = estimate["support"] & gt.isfinite() & (gt > 0.02) & mask.isfinite()
        foreground = valid & (mask > 0.5)
        error = (z.float() - torch.where(valid, gt, 0.0)).abs() / (0.05 * d[:, None, None, None])
        quality = torch.exp(-error.detach()) * foreground
        bce = F.binary_cross_entropy_with_logits(
            estimate["confidence_logits"].float(), quality, reduction="none"
        )

        def avg(value, ok):
            n = ok.flatten(1).sum(1)
            part = value.masked_fill(~ok, 0.0).flatten(1).sum(1) / n.clamp_min(1)
            return part.sum() / (n > 0).sum().clamp_min(1)

        return avg(torch.log1p(error), foreground) + 0.25 * avg(bce, valid)
