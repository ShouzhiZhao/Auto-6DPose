"""Convert Classic detector inputs to SDK observations and export the requested task files."""

import argparse
from pathlib import Path
from argparse import Namespace
from dataclasses import dataclass
from .common import CLASSIC, HERE, read, member, require, digest, write, encode, hash_file, csv_rows
from .inputs import prepare
from .pack import pack
from .localize import localize
from .recover import Session, add_options
from .unified.classic import Job, Worker, view_config
from .unified.finalize import Exporter, records, csv_bytes


@dataclass(frozen=True)
class Subset(Job):
    roster: tuple

    @property
    def keys(self):
        return list(self.roster)


def from_archive(archive, job, inputs):
    raw = member(archive, job.ds)
    (ref,) = [
        r
        for r in read(HERE / "evaluation/submissions.json")
        if r["dataset"] == job.ds
        and r["config"] == "Classic-Single-Multi2D-RGBD"
        and r["task"] == "Detection"
    ]
    require(digest(raw) == ref["csv_sha256"], "Expected original single-view detection CSV")
    data = {}
    for scene, im, o, q, r, t, dt in csv_rows(raw):
        k = int(scene), int(im)
        if k not in data:
            cfg = view_config(inputs, job, k)
            poses = []
            data[k] = dict(
                key=k,
                single=poses,
                base=poses,
                input=digest(encode(cfg)),
                seconds=float(dt),
                upstream=0.0,
            )
        data[k]["single"].append(
            [int(o), float(q), list(map(float, r.split())), list(map(float, t.split()))]
        )
    require(set(data) == set(job.keys), "Incomplete archive")
    return dict(sorted(data.items()))


def classic(a, ds):
    job = Job(ds, a.source, a.mode)
    work = a.work / job.name
    if a.frames:
        subset = sorted(map(tuple, read(a.frames)))
        require(
            subset and set(subset) <= set(job.keys) and len(set(subset)) == len(subset),
            "Invalid subset",
        )
        job = Subset(ds, a.source, a.mode, tuple(subset))
        work = work / digest(encode(subset))
    if a.single:
        work = work / "from-archive"
    inputs = work / "observations"
    args = Namespace(**{**vars(a), "work": work, "inputs": inputs})
    prepare(
        a.root,
        ds,
        a.detectors / f"{ds}-2d.zip",
        inputs,
        a.frames,
        rgb=a.mode == "rgb",
        source=a.source,
    )
    export = Exporter(args)
    if a.single:
        data = from_archive(a.single, job, inputs)
    else:
        for index in range(len(job.chunks)):
            if not job.chunk(work, index).exists():
                if export.worker is None:
                    export.worker = Worker(args)
                export.worker.process(job, index)
        data = records(args, job)
    single = csv_bytes(
        {k: x["single"] for k, x in data.items()},
        {k: x["seconds"] + x["upstream"] for k, x in data.items()},
    )
    detection = single if a.views == "single" else export.fused_csv(job, data)
    filename = f"Auto6DPose_{ds}-test.csv"
    write(a.output / "detection" / filename, detection)
    if a.task == "both":
        loc = localize(a.root, ds, single, "distinct", subset=bool(a.frames))
        if a.views == "multi":
            loc = localize(a.root, ds, detection, "fill", loc, single)
        session = Session(args, job, export.worker)
        loc, audit = session.run(detection, loc, single if a.views == "multi" else None)
        write(a.output / "localization" / filename, loc)
        write(a.output / "recovery" / (ds + ".json"), encode(audit))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=CLASSIC, default=CLASSIC)
    for k, desc in (
        ("root", "BOP dataset root"),
        ("detectors", "Extracted bop-inputs folder"),
        ("work", "Reusable dispatch and inference cache"),
        ("output", "New directory for this run"),
    ):
        p.add_argument("--" + k, required=True, type=Path, help=desc)
    p.add_argument("--mode", choices=("rgbd", "rgb"), default="rgbd")
    p.add_argument("--source", choices=("multi", "default"), default="multi")
    p.add_argument("--views", choices=("single", "multi"), default="multi")
    p.add_argument("--task", choices=("detection", "both"), default="both")
    p.add_argument("--weights", type=Path, default=Path("model.pt"))
    p.add_argument("--rgb-weights", type=Path, help="DA3METRIC-LARGE safetensors for RGB")
    p.add_argument(
        "--frames", type=Path, help="JSON array of [scene_id, image_id] for a single-view subset"
    )
    p.add_argument(
        "--single", type=Path, help="Start Multi2D MV RGB-D from the published SV Detection ZIP"
    )
    add_options(p)
    a = p.parse_args()
    require(len(a.datasets) == len(set(a.datasets)), "Duplicate dataset")
    if a.frames and (a.views != "single" or len(a.datasets) != 1):
        p.error("--frames requires one dataset and --views single")
    if a.single and (a.views, a.source, a.mode) != ("multi", "multi", "rgbd"):
        p.error("--single is a replay boundary for Multi2D MV RGB-D only")
    if (a.mode == "rgb") != bool(a.rgb_weights):
        p.error("Provide --rgb-weights for RGB only")
    require(hash_file(a.weights) == read(HERE.parent / "MODEL.json")["sha256"], "Wrong checkpoint")
    a.output.mkdir(parents=True, exist_ok=False)
    for ds in a.datasets:
        classic(a, ds)
    tasks = ["detection"] if a.task == "detection" else ["detection", "localization"]
    if not a.frames and set(a.datasets) == set(CLASSIC):
        for task in tasks:
            pack(a.output / task, a.output / (task + ".zip"), task, a.root)
    report = dict(
        datasets=a.datasets,
        mode=a.mode,
        source=a.source,
        views=a.views,
        recovery=a.recovery if a.task == "both" else None,
        start="single-view Detection" if a.single else "2D observations",
        checkpoint=read(HERE.parent / "MODEL.json")["sha256"],
        partial=bool(a.frames or set(a.datasets) != set(CLASSIC)),
        files={
            str(f.relative_to(a.output)): hash_file(f)
            for task in tasks
            for f in sorted((a.output / task).glob("*.csv"))
        },
    )
    write(a.output / "complete.json", encode(report))


if __name__ == "__main__":
    main()
