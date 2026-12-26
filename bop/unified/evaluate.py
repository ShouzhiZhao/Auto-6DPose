"""Paired GPU scoring for Classic task directories.

Example from the SDK directory:

    python -m bop.unified.evaluate --toolkit "$TOOLKIT" --datasets "$BOP_PATH" \\
        --baseline "$BASELINE" --results "$WORK/results" --output delta.json \\
        --configs multi-multi-rgbd --sets lmo icbin

Pass a results directory, a directory of task archives with manifest.json,
or the manifest itself as the baseline. Omit filters for all eight configurations,
both tasks and seven datasets. Only the five public splits are scored.
For partial runs use --ready. Continue with --resume on the same command
after writing more CSVs. Keep geometry and annotations fixed when resuming.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace

from ..common import CLASSIC, hash_file, require
from ..evaluation.__main__ import PUBLIC, score, sha, table, validate
from ..evaluation.verify import pose_digest

CONFIGS = tuple(
    f"{v}-{s}-{m}"
    for v, s, m in product(("single", "multi"), ("default", "multi"), ("rgb", "rgbd"))
)
METRICS = {
    "detection": {
        "ap": "bop24_mAP",
        "mm": "bop24_mAP_mssd_mm",
        "mspd_ap": "bop24_mAP_mspd",
        "mssd_ap": "bop24_mAP_mssd",
    },
    "localization": {
        "ar": "bop19_average_recall",
        "vsd": "bop19_average_recall_vsd",
        "mssd_ar": "bop19_average_recall_mssd",
        "mspd_ar": "bop19_average_recall_mspd",
    },
}


class Run:
    """Resolve raw prediction tables or a manifest-bound archive without extracting it."""

    def __init__(self, root):
        root = root.resolve(strict=True)
        self.base = root if root.is_dir() else root.parent
        self.cases = None
        manifest = root / "manifest.json" if root.is_dir() else root
        if manifest.is_file():
            self.cases = {}
            for case in json.loads(manifest.read_bytes())["configurations"]:
                if case["suite"] != "Classic":
                    continue
                stream = {"Multi2D": "multi", "Default": "default"}[case["detector"]]
                key = f"{case['views'].lower()}-{stream}-{case['mode'].lower()}"
                require(key in CONFIGS and key not in self.cases, f"Invalid case {key}")
                self.cases[key] = case

    def load(self, config, task, ds):
        if self.cases is None:
            path = self.base / config / task / f"Auto6DPose_{ds}-test.csv"
            return path.read_bytes() if path.is_file() else None
        case = self.cases.get(config)
        if case is None or task.title() not in case["tasks"]:
            return None
        entry = case["tasks"][task.title()]
        path = (self.base / entry["file"]).resolve(strict=True)
        require(path.is_relative_to(self.base), "Archive outside release directory")
        require(hash_file(path) == entry["sha256"], f"Changed package {path.name}")
        data = table(path, ds)
        require(
            sha(data) == case["sets"][ds][task.title()]["csv_sha256"],
            f"CSV digest differs for {config}/{task}/{ds}",
        )
        return data


def counts(data, targets, task):
    """Class-count bounds only. No pose truth is evaluated for hidden test datasets."""
    meta = validate(data, targets)
    expected = {(x["scene_id"], x["im_id"], x["obj_id"]): x["inst_count"] for x in targets}
    frames = defaultdict(list)
    times = {}
    for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        key = int(r["scene_id"]), int(r["im_id"])
        frames[key].append((int(r["obj_id"]), float(r["score"])))
        times[key] = float(r["time"])
    actual = Counter()
    for key, items in frames.items():
        if task == "detection":
            items = sorted(items, key=lambda x: -x[1])[:100]
        actual.update(key + (o,) for o, _ in items)
    if task == "localization":
        require(
            all(n <= expected.get(k, 0) for k, n in actual.items()), "Localization quota exceeded"
        )
    return dict(
        **meta,
        requested=sum(expected.values()),
        retained_rows=sum(actual.values()),
        seconds_per_present_frame=statistics.mean(times.values()),
        same_class_count_bound=sum(min(actual[k], n) for k, n in expected.items()),
    )


def evaluate(args, task, ds, raw, targets):
    values = counts(raw, targets, task)
    if ds in PUBLIC:
        options = SimpleNamespace(
            task=task,
            renderer=args.renderer,
            datasets=args.datasets,
            toolkit=args.toolkit,
            workers=args.workers,
        )
        with tempfile.TemporaryDirectory(prefix=f"bop-{ds}-") as folder:
            metrics = score(options, ds, raw, Path(folder))
        values["scores"] = {k: 100.0 * metrics[field] for k, field in METRICS[task].items()}
        require(all(0.0 <= v <= 100.0 for v in values["scores"].values()), "Invalid score")
    return values


def aggregate(args, pairs):
    result = {}
    public = [d for d in args.sets if d in PUBLIC]
    for config, task in product(args.configs, args.tasks):
        rows = [pairs.get(f"{config}/{task}/{ds}") for ds in public]
        if not public or not all(rows):
            continue
        means = {
            label: {k: statistics.mean(r[label]["scores"][k] for r in rows) for k in METRICS[task]}
            for label in ("baseline", "unified")
        }
        means["delta_pp"] = {k: means["unified"][k] - means["baseline"][k] for k in METRICS[task]}
        result[f"{config}/{task}"] = dict(public_sets=public, **means)
    return result


def save(args, doc):
    doc["means"] = aggregate(args, doc["pairs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for flag in ("toolkit", "datasets", "baseline", "results", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=CLASSIC, default=CLASSIC)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=CONFIGS)
    parser.add_argument("--tasks", nargs="+", choices=METRICS, default=tuple(METRICS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--renderer",
        choices=["cuda", "vispy", "cpp"],
        default="cuda",
        help="VSD backend: SDK CUDA or official toolkit renderer",
    )
    parser.add_argument("--ready", action="store_true", help="Skip results still pending")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse verified pairs from an earlier report"
    )
    args = parser.parse_args()
    if args.output.suffix != ".json" or (args.output.exists() and not args.resume):
        parser.error("Choose a fresh JSON file or add --resume")
    if args.workers < 1 or any(
        len(x) != len(set(x)) for x in (args.configs, args.tasks, args.sets)
    ):
        parser.error("Use unique selections and a positive worker count")
    args.datasets = args.datasets.resolve(strict=True)
    args.toolkit = args.toolkit.resolve(strict=True)
    return args


def main():
    args = arguments()
    sys.path.insert(0, str(args.toolkit))
    old, new = Run(args.baseline), Run(args.results)
    sdk = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__),
        sdk / "bop/evaluation/__main__.py",
        sdk / "bop/evaluation/localization.py",
        sdk / "pose6d/rendering.py",
        sdk / "pose6d/rasterizer.cu",
    ]
    protocol = dict(
        benchmark="Auto-6DPose Classic comparison",
        unit="percent",
        renderer=args.renderer,
        configs=list(args.configs),
        sets=list(args.sets),
        tasks=list(args.tasks),
        hidden_counts_only=[ds for ds in args.sets if ds not in PUBLIC],
        implementation={str(f.relative_to(sdk)): hash_file(f) for f in files},
        toolkit=sha(
            b"".join(f.read_bytes() for f in sorted(args.toolkit.glob("scripts/eval*.py")))
        ),
    )
    if any(ds in PUBLIC for ds in args.sets):
        require((args.toolkit / "scripts/eval_bop24_pose.py").is_file(), "Missing BOP Toolkit")
    cache = {}
    if args.output.exists():
        previous = json.loads(args.output.read_bytes())
        require(previous["protocol"] == protocol, "Changed settings, choose a new output")
        cache = previous["pairs"]
    doc = dict(protocol=protocol, pairs={}, pending=[])
    jobs = []
    for case, task, ds in product(args.configs, args.tasks, args.sets):
        key = f"{case}/{task}/{ds}"
        current = new.load(case, task, ds)
        if current is None:
            if not args.ready or key in cache:
                raise FileNotFoundError(f"Missing prediction {key}")
            doc["pending"].append(key)
            continue
        baseline = old.load(case, task, ds)
        if baseline is None:
            raise FileNotFoundError(f"Missing baseline {key}")
        labels = args.datasets / ds / "test_targets_bop19.json"
        checks = dict(csv_sha256=[sha(baseline), sha(current)], targets_sha256=hash_file(labels))
        if key in cache:
            row = cache[key]
            require(all(row[k] == v for k, v in checks.items()), f"Changed inputs for {key}")
            doc["pairs"][key] = row
        else:
            jobs.append((key, case, task, ds, checks))
    doc["remaining"] = [job[0] for job in jobs]
    save(args, doc)
    for key, case, task, ds, checks in jobs:
        raw = (old.load(case, task, ds), new.load(case, task, ds))
        targets = (args.datasets / ds / "test_targets_bop19.json").read_bytes()
        require(
            [sha(b) for b in raw] == checks["csv_sha256"]
            and sha(targets) == checks["targets_sha256"],
            f"Inputs changed during run for {key}",
        )
        a, b = [evaluate(args, task, ds, d, json.loads(targets)) for d in raw]
        row = dict(
            **checks,
            baseline=a,
            unified=b,
            equal_pose_score_order=pose_digest(raw[0]) == pose_digest(raw[1]),
        )
        if ds in PUBLIC:
            row["delta_pp"] = {k: b["scores"][k] - a["scores"][k] for k in METRICS[task]}
        doc["pairs"][key] = row
        doc["remaining"].remove(key)
        save(args, doc)
        print(key, row.get("delta_pp", "hidden counts only"), flush=True)
    print(f"{len(doc['pairs'])} pairs, {len(doc['pending'])} inputs pending")


if __name__ == "__main__":
    main()
