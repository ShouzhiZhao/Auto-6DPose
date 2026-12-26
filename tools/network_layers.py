"""Shared layers for image, CAD and pose processing."""

from torch import nn
from pose6d.sensor_pyramid import SensorPyramid
from pose6d.monocular import Mono
from pose6d.visual_encoder import Visual
from pose6d.correspondence_peaks import PeakMatcher

FF = 3072


class Block(nn.Module):
    """One residual attention direction. Use one shared pre-norm for both streams."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, d // 64, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, FF if d == 768 else 4 * d),
            nn.GELU(),
            nn.Linear(FF if d == 768 else 4 * d, d),
        )

    def forward(self, x, context=None, padding=None):
        q = self.norm(x)
        kv = q if context is None else self.norm(context)
        # Empty camera rows are removed upstream before addressing memory.
        x = (
            x
            + self.attention(q, kv, kv, key_padding_mask=padding, need_weights=False)[0]
        )
        return x + self.ff(x)


def blocks(n, d=768):
    return nn.ModuleList(Block(d) for _ in range(n))


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def layers(encoder):
    """Construct the inference bank with its final query table and peak matcher."""
    bank = nn.ModuleDict()
    bank["visual"] = Visual(encoder)
    bank["image"] = nn.ModuleDict(
        dict(
            pyramid=SensorPyramid(),
            mono=Mono(),
            p16=nn.Linear(384, 768),
            context=blocks(3),
            p8_in=nn.Linear(256, 768),
            p8_out=nn.Linear(768, 256),
        )
    )
    bank["surface"] = nn.ModuleDict(
        dict(
            edge=mlp(10, 128, 256),
            point=mlp(522, 768, 768),
            shape=blocks(6),
            template=nn.Linear(4096, 768),
            appearance=blocks(2),
            normal_vis=mlp(771, 256, 1),
        )
    )
    bank["correspondence"] = nn.ModuleDict(
        dict(
            surface_to_image=blocks(4),
            image_to_surface=blocks(4),
            surface_self=blocks(4),
            image_window=blocks(4),
            bidirectional_gate=mlp(1536, 512, 2),
        )
    )
    bank["local"] = nn.ModuleDict(
        dict(
            patch=mlp(128 + 96 + 256 + 32, 512, 384),
            peak_attention=blocks(5, 384),
            local_read=blocks(4),
            reduce=nn.Linear(384, 768),
            surface_context=blocks(6),
            offset_and_covariance=mlp(768 + 384, 384, 6),
        )
    )
    bank["multiview"] = nn.ModuleDict(
        dict(
            pair=mlp(32, 384, 768),
            ray_attention=blocks(4),
            surface_graph=blocks(4),
            camera_weight=mlp(768, 384, 1),
            inlier=mlp(768, 256, 2),
        )
    )
    bank["initialization"] = nn.ModuleDict(
        dict(
            queries=nn.Embedding(64, 768),
            read=blocks(3),
            interact=blocks(3),
            seed=mlp(768, 512, 10),
            assignment=mlp(768, 512, 256),
        )
    )
    bank["refinement"] = nn.ModuleDict(
        dict(
            patch=mlp(256 + 128 + 96 + 64, 768, 768),
            surface=blocks(4),
            rig=blocks(2),
            alignment=blocks(2),
            twist=mlp(768, 512, 10),
            precision=mlp(768, 256, 6),
        )
    )
    bank["verification"] = nn.ModuleDict(
        dict(
            evidence=mlp(256 + 128 + 96 + 64, 768, 768),
            pool=blocks(3),
            compare=blocks(3),
            hit=mlp(768, 512, 32),
            usable=mlp(768, 256, 2),
        )
    )

    bank["local"]["search"] = PeakMatcher()
    return bank
