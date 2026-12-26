"""Generate Classic Multi2D RGB-D Detection from raw proposals with the released engine."""

import argparse
import csv
import io
import time
from pathlib import Path

from .common import (
    CLASSIC,
    HEADER,
    read,
    write,
    hash_file,
    inference_digest,
    require,
    encode,
    pose_fields,
    HERE,
    digest,
)


def predict_frame(engine, path):
    result = engine.predict(path, crop_size=384)
    require(
        result["mode"] == "standard"
        and result["trace"]["kernel"] == "rgbd"
        and len(result["frames"]) == 1,
        "Expected one Standard RGB-D frame",
    )
    rows = result["frames"][0]["poses"]
    require(rows, f"Empty pose result for {path}")
    return [pose_fields(p) for p in rows], result["upstream_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASSIC, required=True)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=Path("model.pt"))
    parser.add_argument(
        "--work", required=True, type=Path, help="Dedicated resumable prediction directory"
    )
    parser.add_argument("--output", type=Path, help="Merge completed frames into one Detection CSV")
    parser.add_argument(
        "--frames", type=Path, help="Optional subset JSON of [scene_id, image_id] pairs"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    ds = args.dataset
    manifest = read(HERE / "classic.json")[ds]
    roster = list(map(tuple, manifest["frames"]))
    keys = roster if args.frames is None else sorted(map(tuple, read(args.frames)))
    require(
        keys and len(set(keys)) == len(keys) and set(keys) <= set(roster), "Invalid frame roster"
    )
    require(0 <= args.shard < args.shards, "Invalid shard id")
    require(args.output or not args.merge_only, "Use --output for --merge-only")
    require(
        not args.output or args.merge_only or args.shards == 1,
        "Use --merge-only after all shards finish",
    )
    weights = read(HERE.parent / "MODEL.json")["sha256"]
    code = inference_digest("single.py", "classic.json", mode="rgbd")
    engine = None
    verified = set()
    result = io.StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(HEADER)
    for s, i in (keys if args.merge_only else keys[args.shard :: args.shards]):
        stem = f"{ds}-{s}-{i}"
        source = args.inputs / (stem + ".json")
        record = args.work / (stem + ".json")
        frame = read(source)
        require((frame["scene_id"], frame["image_id"]) == (s, i), "Unexpected frame")
        require(
            tuple(frame["streams"]) == tuple(manifest["detectors"]), "Wrong sources or source order"
        )
        for k, pin in zip(("rgb", "depth"), manifest["images"][f"{s}/{i}"]):
            require(hash_file(source.parent / frame[k]) == pin, f"Changed {k} for {stem}")
        model_dir = (source.parent / frame["models"]).absolute()
        if model_dir not in verified:
            for asset, pin in manifest["assets"].items():
                require(
                    hash_file(model_dir.parent / asset) == pin
                    and model_dir.name == Path(asset).parts[0],
                    "CAD mismatch",
                )
            verified.add(model_dir)
        binding = dict(
            input=hash_file(source), code=code, weights=weights, key=[ds, s, i]
        )
        if not record.exists():
            require(not args.merge_only, f"Unfinished frame {stem}")
            if engine is None:
                from auto6d import Auto6DPose

                require(hash_file(args.weights) == weights, "Checkpoint does not match MODEL.json")
                engine = Auto6DPose(args.weights)
            begin = time.perf_counter()
            values, upstream = predict_frame(engine, source)
            elapsed = time.perf_counter() - begin
            require(upstream is not None and upstream >= 0, "Detector time missing")
            payload = dict(rows=values, elapsed=elapsed, upstream=upstream)
            write(
                record,
                encode(dict(binding=binding, result=payload, checksum=digest(encode(payload)))),
            )
            print("predicted", stem, len(values), flush=True)
        rec = read(record)
        require(
            rec["binding"] == binding and rec.get("checksum") == digest(encode(rec.get("result"))),
            f"Incompatible existing result {record}",
        )
        payload = rec["result"]
        require(payload["rows"], f"Empty cached result {record}")
        elapsed = payload["elapsed"] + payload["upstream"]
        for row in payload["rows"]:
            writer.writerow([s, i, *row, elapsed])
    if args.output:
        write(args.output, result.getvalue().encode())


if __name__ == "__main__":
    main()
