"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
import cv2
import numpy as np

def crop_transform(mask, size, pad):
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        raise ValueError("Cannot crop an empty visible mask")
    scale = size / (pad * max(w, h))
    # Pixel centers in OpenCV are at integer coordinates.
    cx, cy = x + 0.5 * (w - 1), y + 0.5 * (h - 1)
    c = 0.5 * (size - 1)
    return np.array(
        [[scale, 0, c - scale * cx], [0, scale, c - scale * cy], [0, 0, 1]], dtype=np.float32
    )
