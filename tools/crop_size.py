"""Shared input sizes for the pose network, independent of CUDA initialization."""

DEFAULT_CROP_SIZE = 384
CROP_SIZES = (256, 384, 512, 768, 1024)


def validate_crop_size(size):
    if type(size) is not int or size not in CROP_SIZES:
        raise ValueError(f"crop_size must be one of {CROP_SIZES}, got {size!r}")
    return size


def add_crop_size_argument(parser):
    parser.add_argument(
        "--crop-size",
        type=int,
        choices=CROP_SIZES,
        default=DEFAULT_CROP_SIZE,
        help="Square pose-network crop side in pixels (default: %(default)s)",
    )
