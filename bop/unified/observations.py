"""Convert named detector packets to plain masks, IDs and confidences before pose inference."""

from auto6d.inputs import _view
from ..common import require

RGB_SOURCES = ("spot", "cnos", "muse", "nids")
DEPTH_SOURCES = ("spot", "sam6d", "cnos", "muse", "nids", "noctis", "clon")


def packet(cfg, mode, source):
    require(mode in ("rgb", "rgbd") and source in ("default", "multi"), "Unknown input")
    names = ("cnos",) if source == "default" else RGB_SOURCES if mode == "rgb" else DEPTH_SOURCES
    obs = {k: cfg[k] for k in ("scene_id", "image_id", "K", "rgb", "models")}
    if mode == "rgbd":
        obs.update(depth=cfg["depth"], depth_scale=cfg["depth_scale"])
    obs["streams"] = {k: cfg["streams"][k] for k in names}
    return obs


def prepare_view(folder, cfg, mode):
    require(("depth" in cfg) == (mode == "rgbd"), "Unsupported sensor configuration")
    view = _view(folder, cfg, 0, cfg["scene_id"], cfg["image_id"], precise_camera=True)
    require(view.detections, "No masks in benchmark input")
    require((view.depth is not None) == (mode == "rgbd"), "Missing sensor measurements")
    return view


def detector_time(cfg):
    seconds = 0.0
    for rows in cfg["streams"].values():
        times = {float(r["time"]) for r in rows}
        if times:
            require(len(times) == 1 and min(times) >= 0, "Invalid timing")
            seconds += times.pop()
    return seconds
