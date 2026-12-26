"""Optional second look for weakly supported surfaces in one observation."""

from __future__ import annotations
import torch
from . import (
    region_context as context,
    repeated_instances as repeat,
    shape_comparison as shape,
)
from . import pose_recovery as recovery
from .validation import require


@torch.inference_mode()
def finalize(runner, poses, mode):
    frame = runner.frame
    stack = runner.config["stack"]
    if stack not in ("cluster", "focus_peaks") or mode == "base":
        return poses, dict(mode="base", requests=0)
    require(mode in ("wide", "rank", "both"), "Unknown second look")
    db = runner.db
    sensor = db.frame(*runner.key)
    stats = dict(mode=mode, requests=0)
    if mode in ("wide", "both"):
        names = tuple(
            s
            for s in ("spot", "sam6d", "cnos", "muse", "nids", "noctis", "clon")
            if s in frame.detector_seconds
        )
        candidates = context.pick(frame.source_rows, frame.rows, names)
        metadata = {**(frame.catalog or {}), **frame.info}
        depth = frame.depth * frame.depth_scale
        depth[frame.depth == 65535] = 0
        rows = context.locate(candidates, poses, metadata, depth, frame.K)
        runner._dense_used.extend(rows)
        recovery._ensure_meshes(runner.app, frame, rows)

        def requests():
            for row in rows:
                oid = row["oid"]
                if oid not in db.input_cads:
                    db.input_cads[oid] = context.adapter.cad_entry(
                        frame.meshes[oid], frame.info[str(oid)], runner.dev
                    )
                yield context.request(
                    row, frame.rgb, depth, frame.K, db.input_cads[oid], runner.dev,
                    crop_size=frame.crop_size,
                )

        packet = runner._predict(requests()) if rows else None
        poses, stats["context"] = context.solve(
            rows, packet, db, runner.key, runner.dev, poses
        )
        stats["requests"] = len(rows)
        runner.stats["requests"] += len(rows)
    if mode in ("rank", "both"):
        verify = repeat.apply if stack == "cluster" else shape.apply
        poses, stats["rerank"] = verify(sensor, db, poses)
    return poses, stats
