"""Classic RGB-D detection using static-scene registration and joint pose proposals."""

from .pipeline import calibrate, detect_scene

__all__ = ["calibrate", "detect_scene"]
