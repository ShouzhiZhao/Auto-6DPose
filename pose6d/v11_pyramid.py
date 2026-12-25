"""Final V11 sensor pyramid. No historical task weights or pose inputs."""

import torch
from torch import nn
from torch.nn import functional as F


def stage(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.GroupNorm(16, b), nn.SiLU(), Residual(b)
    )


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(16, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
            nn.GroupNorm(16, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
        )

    def forward(self, x):
        return x + self.block(x)


class SensorPyramid(nn.Module):
    """Flatten the cameras into the batch. Taps are supplied by the shared Visual."""

    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList(
            stage(a, b) for a, b in ((10, 96), (96, 128), (128, 256), (256, 384))
        )
        self.taps = nn.ModuleList(nn.Conv2d(1024, 192, 1) for _ in range(4))
        self.fuse = nn.Sequential(nn.Conv2d(1152, 384, 1), Residual(384))
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 1), Residual(b))
            for a, b in ((640, 256), (384, 128), (224, 96))
        )

    def forward(self, rgb, mask, K, diameter, taps, depth=None):
        b, _, h, w = rgb.shape
        if len(taps) != 4 or any(f.shape != (b, 1024, h // 16, w // 16) for f in taps):
            raise ValueError("Expected the four calibrated DINOv3 feature maps")
        if (
            h % 16
            or w % 16
            or mask.shape != (b, 1, h, w)
            or K.shape != (b, 3, 3)
            or diameter.shape != (b,)
        ):
            raise ValueError("Bad ROI, K or diameter shape")
        if depth is not None and depth.shape != mask.shape:
            raise ValueError("Depth must be aligned to the crop")
        with torch.autocast(rgb.device.type, enabled=False):
            mask = mask.float().clamp(0, 1)
            rgb = rgb.float()
            z = depth.float() if depth is not None else torch.zeros_like(mask)
            measured = (mask > 0.5) & z.isfinite() & (z > 0.02)
            mid = z.masked_fill(~measured, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()
            dz = torch.where(measured, z - mid[:, None, None, None], 0.0) / diameter[
                :, None, None, None
            ].clamp_min(1.0e-6)
            rim = F.max_pool2d(mask, 5, 1, 2) + F.max_pool2d(-mask, 5, 1, 2)
            v, u = torch.meshgrid(
                torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij"
            )
            pixels = torch.stack([u, v, torch.ones_like(v)]).flatten(1).float()
            ray = F.normalize(torch.linalg.solve(K.float(), pixels), dim=1).reshape(b, 3, h, w)
            x = torch.cat(
                (
                    (rgb * 2 - 1) * (0.2 + 0.8 * mask),
                    mask,
                    rim,
                    dz.clamp(-1, 1),
                    measured.float(),
                    ray,
                ),
                1,
            )
        levels = []
        for layer in self.levels:
            x = layer(x)
            levels.append(x)
        feats = [proj(tap) for proj, tap in zip(self.taps, taps, strict=True)]
        x = self.fuse(torch.cat([*feats, levels.pop()], 1))
        result = dict(p16=x)
        for name, layer, skip in zip(("p8", "p4", "p2"), self.up, reversed(levels), strict=True):
            x = layer(
                torch.cat(
                    (
                        F.interpolate(
                            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ),
                    1,
                )
            )
            result[name] = x
        return result
