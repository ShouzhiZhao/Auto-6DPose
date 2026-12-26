"""Auto-6DPose public Python interface."""

from .schema import View, Detection, Observation

# Five crop sizes, two orientation layouts per size, and room for rig signatures.
DEFAULT_GRAPH_CACHE_SIZE = 12

__all__ = ["Auto6DPose", "View", "Detection", "Observation", "load"]


def __getattr__(name):
    if name == "Auto6DPose":
        from .engine import Auto6DPose

        return Auto6DPose
    if name == "load":
        from .inputs import load

        return load
    raise AttributeError(name)
