"""Mode arguments shared by the single-process and batch SDK commands."""

import argparse

from . import DEFAULT_GRAPH_CACHE_SIZE


def _positive_graph_count(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("graph cache size must be a positive integer")
    return n


def add_modes(parser):
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use Fast for individual images or calibrated rigs (default: Standard)",
    )
    parser.add_argument(
        "--graph-cache-size",
        type=_positive_graph_count,
        default=DEFAULT_GRAPH_CACHE_SIZE,
        metavar="N",
        help="Maximum CUDA graph signatures per model instance (default: %(default)s)",
    )
    parser.add_argument(
        "--no-precision-graph",
        action="store_false",
        dest="precision_graph",
        help="Disable private CUDA graph replay without changing the CAD cache setting",
    )
    parser.add_argument(
        "--calibration",
        choices=["auto", "provided", "estimate"],
        help="Standard camera registration policy (default: auto)",
    )
    parser.add_argument(
        "--no-recheck", action="store_true", help="Keep supplied CAD labels in Standard"
    )
    parser.add_argument(
        "--no-polish",
        action="store_true",
        help="Skip optional Standard scene refinement",
    )


def validate_modes(parser, args):
    if args.fast and (
        args.calibration is not None or args.no_recheck or args.no_polish
    ):
        parser.error(
            "--calibration, --no-recheck and --no-polish require Standard mode"
        )
    if args.calibration is None:
        args.calibration = "auto"


def decode(args, path, load):
    """Keep the explicit calibration decision when passing decoded inputs to a worker."""
    if not args.fast:
        from .scene import load_scene

        return load_scene(path, args.calibration, not args.no_recheck)
    return load(path), None


def predict(model, observation, args, calibration):
    if args.fast:
        return model.predict(observation, fast=True)
    return model.predict(
        observation,
        calibration=calibration,
        recheck=not args.no_recheck,
        polish=not args.no_polish,
    )
