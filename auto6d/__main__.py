"""Process calibrated observations or offline static scenes with Auto-6DPose."""

import argparse
import json
import os
import time
from pathlib import Path

from tools.crop_size import add_crop_size_argument

from . import _cli


def main():
    parser = argparse.ArgumentParser(
        prog="Auto-6DPose", description=__doc__, allow_abbrev=False
    )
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
    add_crop_size_argument(parser)
    parser.add_argument("--device", default="cuda:0")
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
    _cli.add_modes(parser)
    args = parser.parse_args()
    _cli.validate_modes(parser, args)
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
            precision_graph=args.precision_graph,
            graph_cache_size=args.graph_cache_size,
            cache_mib=args.cache_mib,
            crop_size=args.crop_size,
        )
    setup = time.perf_counter() - start
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=dest.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            for index, path in enumerate(args.input):
                if args.check:
                    obs, calibration = _cli.decode(args, path, load)
                    result = dict(
                        check=True,
                        mode="fast" if args.fast else "standard",
                        views=len(obs.views),
                        masks=[len(v.detections) for v in obs.views],
                    )
                    if not args.fast:
                        result.update(
                            calibration=calibration, catalog=sorted(obs.models)
                        )
                    else:
                        models = validate(obs)
                        groups = (
                            associate(
                                obs.views,
                                {o: i["diameter"] for o, (_, i) in models.items()},
                            )
                            if len(obs.views) > 1
                            else []
                        )
                        result.update(
                            associated=[g.indices for g in groups],
                            active_cads=sorted(models),
                        )
                else:
                    result = _cli.predict(engine, path, args, args.calibration)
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
