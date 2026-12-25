"""Public observation contract. Geometry outside network tensors is in millimetres."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    oid: int
    mask: np.ndarray
    score: float = 1.0
    source: str = "provided"
    instance: str | None = None


@dataclass
class View:
    rgb: np.ndarray
    K: np.ndarray
    view_to_ref: np.ndarray = field(default_factory=lambda: np.eye(4))
    depth: np.ndarray | None = None
    detections: list[Detection] = field(default_factory=list)
    frame_key: tuple[int, int] = (0, 0)
    clock: dict[str, float] = field(default_factory=dict)


@dataclass
class Observation:
    views: list[View]
    models: dict[int, tuple[Any, dict]]
    detector_seconds: float | None = None

    @property
    def ensemble(self):
        """Inspect the source selection with original external IDs."""
        from .inputs import ensemble

        return ensemble(self.views[0], self.models)[0]
