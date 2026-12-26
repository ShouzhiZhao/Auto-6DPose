"""DINOv3-L/16 image features for camera crops and CAD templates."""

import torch
from torch import nn


class Visual(nn.Module):
    """Use raw RGB crops. Keep DINO's deterministic eval-mode positional encoding."""

    taps = (5, 11, 17, 23)

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.eval()
        if len(self.encoder.blocks) != 24:
            raise ValueError("The encoder requires DINOv3-L/16 with 24 blocks")
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, image):
        """Return normalized patch features at blocks 5/11/17/23 for BCHW RGB in [0, 1]."""
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("Expected floating point BCHW RGB")
        b, _, h, w = image.shape
        if not b or not h or not w or h % 16 or w % 16:
            raise ValueError("Use nonempty RGB crops divisible by 16")
        rgb = (image.detach().float() - self.mean) / self.std
        return self.encoder.get_intermediate_layers(rgb, n=self.taps, reshape=True, norm=True)
