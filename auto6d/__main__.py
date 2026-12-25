"""Process calibrated observations or offline static scenes with Auto-6DPose."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="Auto-6DPose", description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        type=Path,
        help="one JSON observation per file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new JSON file (JSONL for several inputs)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "model.pt",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--metric-weights", type=Path, help="optional frozen DA3METRIC-LARGE weights"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate observations and associations without loading weights",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable execution caches without changing the requested pose policy",
    )
    parser.add_argument(
        "--rgb-weights",
        type=Path,
        help="DA3METRIC-LARGE for single-image calibrated pose ranking",
    )
    parser.add_argument(
        "--cache-mib",
        type=int,
        default=1536,
        help="Per-worker retained CAD storage limit",
    )
    parser.add_argument(
        "--high-precision",
        action="store_true",
        help="Enable high-precision inference for one image or a static scene",
    )
    parser.add_argument(
        "--calibration", choices=["auto", "provided", "estimate"], default="auto"
    )
    parser.add_argument(
        "--no-recheck",
        action="store_true",
        help="Keep supplied CAD labels in high-precision mode",
    )
    parser.add_argument(
        "--no-polish",
        action="store_true",
        help="Skip multi-camera refinement in high-precision mode",
    )
    args = parser.parse_args()
    if not args.high_precision and (
        args.calibration != "auto" or args.no_recheck or args.no_polish
    ):
        parser.error("These options require --high-precision")
    if args.rgb_weights and args.metric_weights:
        parser.error("Choose just one of --rgb-weights and --metric-weights")
    dest = args.output
    if dest.exists() or dest.is_symlink():
        parser.error("Choose a new --output file")
    if not args.check and not args.checkpoint.is_file():
        parser.error("Missing --checkpoint model.pt")
    from . import Auto6DPose, load
    from .association import associate
    from .engine import validate

    dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if not args.check:
        engine = Auto6DPose(
            args.checkpoint,
            args.device,
            rgb_weights=args.rgb_weights,
            optimize=not args.no_optimize,
            cache_mib=args.cache_mib,
        )
        if args.metric_weights:
            from .metric import Metric

            engine.metric = Metric(args.metric_weights, engine.device)
    setup = time.perf_counter() - start
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=dest.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            for index, path in enumerate(args.input):
                if args.high_precision and args.check:
                    from .scene import load_scene

                    obs, mode = load_scene(path, args.calibration, not args.no_recheck)
                    result = dict(
                        check=True,
                        high_precision=True,
                        calibration=mode,
                        views=len(obs.views),
                        catalog=sorted(obs.models),
                        masks=[len(v.detections) for v in obs.views],
                    )
                elif args.check:
                    obs = load(path)
                    models = validate(obs)
                    groups = (
                        associate(
                            obs.views,
                            {o: i["diameter"] for o, (_, i) in models.items()},
                        )
                        if len(obs.views) > 1
                        else []
                    )
                    result = dict(
                        check=True,
                        views=len(obs.views),
                        masks=[len(v.detections) for v in obs.views],
                        associated=[g.indices for g in groups],
                        active_cads=sorted(models),
                        ensemble=obs.ensemble is not None,
                    )
                else:
                    result = (
                        engine.predict_high_precision(
                            path,
                            calibration=args.calibration,
                            recheck=not args.no_recheck,
                            polish=not args.no_polish,
                        )
                        if args.high_precision
                        else engine.predict(path)
                    )
                    result["setup_seconds_share"] = setup / len(args.input)
                result["index"] = index
                stream.write(
                    json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                )
            stream.close()
            os.link(temp, dest)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
