"""Run BOP24 detection or BOP19 localization scoring, one CUDA device per process."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import zipfile

PUBLIC = ("lmo", "icbin", "tless", "tudl", "ycbv")
HELD_OUT = ("hb", "itodd", "ipd", "itoddmv", "xyzibd")
HEADER = ["scene_id", "im_id", "obj_id", "score", "R", "t", "time"]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def table(results, dataset):
    """Accept a single task ZIP or a directory with one CSV per dataset."""
    suffix = f"_{dataset}-test.csv"
    if results.is_file() and results.suffix == ".zip":
        with zipfile.ZipFile(results) as archive:
            members = [p for p in archive.namelist() if p.endswith(suffix)]
            if len(members) != 1:
                raise ValueError(f"Expected one {suffix} member in {results}")
            return archive.read(members[0])
    if results.is_dir():
        paths = list(results.glob(f"*{suffix}"))
    else:
        paths = [results] if results.name.endswith(suffix) else []
    if len(paths) != 1:
        raise ValueError(f"Expected one {suffix} prediction table at {results}")
    return paths[0].read_bytes()


def validate(data, targets):
    import numpy as np

    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    if next(reader, []) != HEADER:
        raise ValueError("Expected a BOP 6D pose header")
    frames = {(row["scene_id"], row["im_id"]) for row in targets}
    times = {}
    values = []
    for scene, image, oid, score, rotation, translation, elapsed in reader:
        key = int(scene), int(image)
        seconds = float(elapsed)
        if key not in frames or int(oid) <= 0 or times.setdefault(key, seconds) != seconds:
            raise ValueError(f"Unexpected key, object or timing at {key}")
        r, t = rotation.split(), translation.split()
        if len(r) != 9 or len(t) != 3:
            raise ValueError(f"Invalid pose at {key}")
        values.append([score, *r, *t, seconds])
    x = np.asarray(values, dtype=float)
    if not values or not np.isfinite(x).all() or np.any(x[:, 12] <= 0):
        raise ValueError("Expected finite predictions and positive optical depth")
    rot = x[:, 1:10].reshape(-1, 3, 3)
    if (
        np.max(abs(np.linalg.det(rot) - 1)) >= 0.003
        or np.max(abs(rot @ rot.transpose(0, 2, 1) - np.eye(3))) >= 0.003
    ):
        raise ValueError("Invalid 3D rotation")
    return dict(rows=len(values), target_frames=len(frames), frames_with_predictions=len(times))


def score(args, dataset, data, folder):
    # Normalize the method prefix. BOP parses dataset and split from the filename.
    src = folder / f"Auto6DPose_{dataset}-test.csv"
    src.write_bytes(data)
    if args.task == "localization" and args.renderer == "cuda":
        from .localization import evaluate

        return evaluate(args.datasets / dataset, src, dataset)
    detect = args.task == "detection"
    script = "eval_bop24_pose.py" if detect else "eval_bop19_pose.py"
    cmd = [
        sys.executable,
        "-B",
        str(args.toolkit / "scripts" / script),
        "--results_path",
        str(folder),
        "--result_filenames",
        src.name,
        "--eval_path",
        str(folder / "eval"),
        "--use_gpu",
        "--device",
        "cuda:0",
        "--num_workers",
        str(args.workers),
        "--targets_filename",
        "test_targets_bop19.json",
    ]
    if not detect:
        cmd += ["--renderer_type", args.renderer]
    env = dict(os.environ, BOP_PATH=str(args.datasets), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(args.toolkit), env.get("PYTHONPATH", "")])
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env["PATH"]])
    log = folder / "toolkit.log"
    with log.open("w") as log_file:
        code = subprocess.run(
            cmd, cwd=args.toolkit, env=env, stdout=log_file, stderr=subprocess.STDOUT
        ).returncode
    text = log.read_text(errors="replace")
    if (
        code
        or "Falling back to" in text
        or text.count("Using device=cuda:0") < (3 if detect else 2)
    ):
        raise RuntimeError(
            f"BOP Toolkit failed or used an unexpected backend on {dataset}\n{text[-4000:]}"
        )
    scores = folder / "eval" / src.stem / ("scores_bop24.json" if detect else "scores_bop19.json")
    return json.loads(scores.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", required=True, type=Path, help="BOP Toolkit checkout")
    parser.add_argument(
        "--datasets", required=True, type=Path, help="Parent of the BOP dataset folders"
    )
    parser.add_argument("--task", choices=["detection", "localization"], required=True)
    parser.add_argument("--results", required=True, type=Path, help="Task ZIP, CSV or directory")
    parser.add_argument("--output", required=True, type=Path, help="Score report JSON")
    parser.add_argument("--sets", nargs="+", choices=PUBLIC + HELD_OUT, default=PUBLIC)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--renderer",
        choices=["vispy", "cpp", "cuda"],
        default="vispy",
        help="VSD renderer. cuda selects the Auto-6DPose CUDA replay implementation.",
    )
    args = parser.parse_args()
    args.toolkit = args.toolkit.resolve()
    args.datasets = args.datasets.resolve()
    if args.workers < 1 or len(set(args.sets)) != len(args.sets):
        parser.error("Specify positive workers and distinct datasets")
    if set(args.sets) & set(HELD_OUT):
        parser.error(
            "Hidden test labels require server scoring. See verify.py for public result checks."
        )
    if not (args.toolkit / "scripts/eval_bop24_pose.py").is_file():
        parser.error("Missing BOP Toolkit checkout")
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose an unused JSON output filename")
    version = subprocess.run(
        ["git", "-C", str(args.toolkit), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    sys.path.insert(0, str(args.toolkit))
    report = dict(task=args.task, toolkit_revision=version.stdout.strip() or None, datasets={})
    if args.task == "localization":
        report["vsd_renderer"] = args.renderer
    for ds in args.sets:
        data = table(args.results, ds)
        targets = (args.datasets / ds / "test_targets_bop19.json").read_bytes()
        record = validate(data, json.loads(targets))
        with tempfile.TemporaryDirectory(prefix=f"bop-{ds}-") as work:
            metrics = score(args, ds, data, Path(work))
        report["datasets"][ds] = dict(
            **record, csv_sha256=sha(data), targets_sha256=sha(targets), metrics=metrics
        )
        print(ds, metrics, flush=True)
    keys = (
        ["bop24_mAP", "bop24_mAP_mssd_mm"] if args.task == "detection" else ["bop19_average_recall"]
    )
    report["mean"] = {
        k: statistics.mean(row["metrics"][k] for row in report["datasets"].values()) for k in keys
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print("Mean over", args.sets, report["mean"])


if __name__ == "__main__":
    main()
