"""A single-image RGB add-on for the frozen Auto-6DPose inference API."""

from pathlib import Path
from dataclasses import replace
import time, json, torch

from auto6d.metric import Metric
from tools.cad_key import appearance_key
from . import repeated, surface, assist, soft, certainty


class ImageRefinement:
    """No network download or target lookup. Other sensor modes pass through untouched."""

    def __init__(self, weights, device="cuda:0", calibration=None):
        self.device = device
        self.metric = weights if isinstance(weights, Metric) else Metric(weights, device)
        path = (
            Path(calibration)
            if calibration
            else Path(__file__).with_name("render_trials.json")
        )
        self.records = json.loads(path.read_bytes())["trials"]

    @torch.inference_mode()
    def refine(self, obs, result):
        if len(obs.views) != 1 or obs.views[0].depth is not None or not result["poses"]:
            return result
        if result["method"] != "Auto-6DPose" or result["translation_unit"] != "mm":
            raise ValueError("Incompatible pose model")
        tic = time.perf_counter()
        # The frozen per-image estimator sums CAD samples in first detection
        # order. A dictionary sorted by external ID changes FP64 reduction order.
        active = dict.fromkeys(d.oid for d in obs.views[0].detections)
        obs = replace(obs, models={o: obs.models[o] for o in active})
        used = {r["obj_id"] for r in result["poses"]}
        trials = {
            o: self.records.get(appearance_key(m), [])
            for o, (m, _) in obs.models.items()
            if o in used
        }
        rows, stats = repeated.refine(obs, result["poses"], self.device)
        local, diagnostics = surface.refine(obs, rows, self.metric, trials)
        aligned = assist.align(obs, rows, self.device, local, diagnostics)
        ownership = soft.ownership(obs, aligned, self.device)
        poses, summary = certainty.finalize(aligned, diagnostics, ownership)
        order = sorted(range(len(poses)), key=lambda i: -poses[i]["score"])
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - tic
        details = dict(
            mode="single-rgb-calibrated",
            **summary,
            phase=dict(stats),
            anchors=diagnostics["anchors"],
            supported_cads=diagnostics["sources"],
            photo=diagnostics["photo"],
            seconds=dt,
        )
        return dict(
            result,
            poses=poses,
            score_order=order,
            seconds=result["seconds"] + dt,
            trace=dict(result["trace"], refinement=details),
        )
