"""DINOv3-L/16 image features with an adaptive four-block suffix for V11."""

import torch
from torch import nn

from .pretrained import SHA, load_dino


class Visual(nn.Module):
    """Use raw RGB crops. Keep DINO's deterministic eval-mode positional encoding."""

    taps = (5, 11, 17, 23)
    suffix = (20, 21, 22, 23)

    def __init__(self):
        super().__init__()
        self.encoder = load_dino().requires_grad_(False).eval()
        if len(self.encoder.blocks) != 24:
            raise ValueError("V11 requires DINOv3-L/16 with 24 blocks")
        for i in self.suffix:
            self.encoder.blocks[i].requires_grad_(True)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def train(self, mode=True):
        super().train(mode)
        # DINO's train mode randomly rescales RoPE. Autograd is independent of this flag.
        self.encoder.eval()
        return self

    def forward(self, image):
        """Return normalized patch features at blocks 5/11/17/23 for BCHW RGB in [0, 1]."""
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("Expected floating point BCHW RGB")
        b, _, h, w = image.shape
        if not b or not h or not w or h % 16 or w % 16:
            raise ValueError("Use nonempty RGB crops divisible by 16")
        # Raw camera pixels are fixed. The first graph-producing operation is in block 20.
        rgb = (image.detach().float() - self.mean) / self.std
        return self.encoder.get_intermediate_layers(rgb, n=self.taps, reshape=True, norm=True)

    def _named_suffix(self):
        for i in self.suffix:
            yield from self.encoder.blocks[i].named_parameters(prefix=f"blocks.{i}")

    def suffix_parameters(self):
        """Trainable visual tensors to exclude from the task-specific optimizer groups."""
        for _, param in self._named_suffix():
            yield param

    def parameter_groups(self, lr_scale=0.05, weight_decay=0.04):
        """AdamW groups. The scheduler sets group['lr'] = task_lr * group['lr_scale']."""
        return [
            dict(
                params=[p for p in self.suffix_parameters() if (p.ndim > 1) == decay],
                lr_scale=lr_scale,
                weight_decay=weight_decay if decay else 0.0,
            )
            for decay in (True, False)
        ]

    def export_suffix(self):
        """Snapshot only the learned tensors. Fixed QKV bias masks come from the verified base."""
        return dict(
            vision_sha=SHA,
            model={name: p.detach().clone() for name, p in self._named_suffix()},
        )

    @torch.no_grad()
    def load_suffix(self, payload):
        """Validate the complete payload before changing any parameter or optimizer reference."""
        if (
            not isinstance(payload, dict)
            or payload.keys() != {"vision_sha", "model"}
            or payload["vision_sha"] != SHA
        ):
            raise ValueError("Expected a V11 visual suffix and the verified DINOv3 SHA")
        state = payload["model"]
        expected = dict(self._named_suffix())
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError("Expected exactly the parameters of DINOv3 blocks 20–23")
        for name, p in expected.items():
            value = state[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or value.is_meta
                or value.shape != p.shape
                or value.dtype != p.dtype
            ):
                raise ValueError(f"Invalid visual parameter {name}")
        if not torch.stack([t.isfinite().all() for t in state.values()]).all():
            raise ValueError("Non-finite DINOv3 suffix")
        for name, p in expected.items():
            p.copy_(state[name])
