"""Shared single-image and scene solvers used by the SDK and offline clients."""

from .solver import PrecisionSolver, predict

__all__ = ["PrecisionSolver", "predict"]
