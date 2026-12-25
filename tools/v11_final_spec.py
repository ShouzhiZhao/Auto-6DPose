"""V11 final parameter ledger and tensor contracts, not the pilot training model.

The layer groups are instantiated on meta tensors. A block denotes one
direction of attention plus its own MLP. A repeated solver iteration,
a replicated camera or a rendered template never duplicates trainable weights.
"""

from pathlib import Path
import json
import sys
import torch
from torch import nn
from pose6d.v11_pyramid import SensorPyramid
from pose6d.mono_v11 import Mono
from pose6d.v11_visual import Visual

ROOT = Path(__file__).resolve().parents[1]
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


def layers(*, materialize=False):
    sys.path.insert(0, str(ROOT / ".deps_dino"))
    try:
        from dinov3.hub.backbones import dinov3_vitl16
    finally:
        sys.path.pop(0)
    with torch.device("cpu" if materialize else "meta"):
        if materialize:
            vision = Visual()
        else:
            vision = dinov3_vitl16(pretrained=False).requires_grad_(False)
            for i in Visual.suffix:
                vision.blocks[i].requires_grad_(True)
        bank = nn.ModuleDict()
        bank["visual"] = vision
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
                queries=nn.Embedding(16, 768),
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
        from pose6d.v11_peak import PeakMatcher

        bank["local"]["search"] = PeakMatcher()
    return bank


