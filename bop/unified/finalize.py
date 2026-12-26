"""Fuse complete Classic scenes, export both tasks, and package complete seven-set runs."""

import argparse, csv, fcntl, io, time
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from ..common import HERE, CLASSIC, HEADER, require, encode, read, write, digest, hash_file
from ..localize import localize
from ..recover import Session, add_options
from ..tables import write_scene
from ..pack import pack
from .classic import Job, Worker, atomic_replace, code_id, load, save, view_config
from .__main__ import ORDER


@lru_cache(None)
def version(mode):
    return code_id(mode)


def records(args, job):
    joined = {}
    for i, keys in enumerate(job.chunks):
        data = load(job.chunk(args.work, i))
        require(
            data["code"] == version(job.mode) and data["job"] == job.name,
            "Mismatched software or inputs",
        )
        require([tuple(r["key"]) for r in data["rows"]] == keys, "Wrong frame roster")
        for k, row in zip(keys, data["rows"], strict=True):
            cfg = view_config(args.inputs, job, k)
            require(row["input"] == digest(encode(cfg)), "Sensor or detector changed")
            joined[k] = row
    return joined


def csv_bytes(rows, times):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    write_scene(writer, rows, times, 0.0)
    return buf.getvalue().encode()


class Exporter:
    def __init__(self, args):
        self.args = args
        self.worker = None

    def export(self, job):
        a = self.args
        print("export", job.name, flush=True)
        data = records(a, job)
        times = {k: v["seconds"] + v["upstream"] for k, v in data.items()}
        single = csv_bytes({k: v["single"] for k, v in data.items()}, times)
        write(job.table(a.work, "single", "detection"), single)
        det = self.fused_csv(job, data)
        write(job.table(a.work, "multi", "detection"), det)
        # Seal both Detection tables before reading any localization requests.
        # MV support is always the original SV projection, never its recovered output.
        session = Session(a, job, self.worker)
        prior = localize(a.root, job.ds, single, "distinct")
        for view, raw, support in (("single", single, None), ("multi", det, single)):
            path = job.table(a.work, view, "localization")
            audit_path = job.directory(a.work) / (view + "-recovery.json")
            if path.is_file():
                require(audit_path.is_file(), "Missing recovery receipt")
                require(read(audit_path)["output"] == hash_file(path), "Stale Localization table")
                continue
            base = (
                prior if view == "single" else localize(a.root, job.ds, det, "fill", prior, single)
            )
            result, audit = session.run(raw, base, support)
            # A crash before the CSV is published can leave just this receipt.
            atomic_replace(audit_path, encode(dict(output=digest(result), frames=audit)))
            write(path, result)
        self.worker = session.worker
        report = {}
        for view in ("single", "multi"):
            for task in ("detection", "localization"):
                p = job.table(a.work, view, task)
                report[str(p.relative_to(a.work))] = hash_file(p)
        write(job.directory(a.work) / "checksums.json", encode(report))
        print("verified", job.name, len(data), flush=True)

    def fused_csv(self, job, data):
        a = self.args
        times = {k: v["seconds"] + v["upstream"] for k, v in data.items()}
        joined = {}
        total = {}
        for s, part in groupby(data, lambda k: k[0]):
            items = {k: data[k] for k in part}
            path = job.directory(a.work) / f"scene-{s}.z"
            source = digest(encode([version(job.mode), list(items.values())]))
            if not path.exists():
                if self.worker is None:
                    self.worker = Worker(a)
                record = self.worker.fuse(job, s, items)
                save(path, dict(source=source, record=record), final=True)
            result = load(path)
            require(result["source"] == source, "Scene cache changed")
            block = result["record"]
            require(
                sorted(tuple(k) for k, _ in block["rows"]) == list(items), "Wrong camera grouping"
            )
            for k, group in block["rows"]:
                require(group, "Empty pose list after fusion")
                key = tuple(k)
                joined[key] = group
                total[key] = times[key] + block["elapsed"] / len(items)
        return csv_bytes(joined, total)

    def run(self):
        a = self.args
        jobs = [
            Job(ds, source, mode)
            for mode in ("rgbd", "rgb")
            for ds in ORDER
            for source in ("default", "multi")
            if ds in a.datasets and a.mode in (mode, "both") and a.source in (source, "both")
        ]
        for mode in {job.mode for job in jobs}:
            stamp = a.work / f"{mode}-solver.json"
            if stamp.exists():
                require(
                    read(stamp)["code"] == version(mode),
                    "Run with the same release used for prediction",
                )
        protocol = digest(
            encode(
                [
                    hash_file(p)
                    for p in (
                        Path(__file__),
                        HERE / "localize.py",
                        HERE / "guard.py",
                        HERE / "recover.py",
                        HERE.parent / "auto6d/precision/recovery.py",
                        HERE.parent / "auto6d/precision/selection.py",
                        HERE / "pack.py",
                    )
                ]
            )
        )
        write(a.work / "finalize.json", encode(dict(code=protocol, recovery=a.recovery)))
        while True:
            todo = []
            for job in jobs:
                if (job.directory(a.work) / "checksums.json").exists():
                    continue
                if all(job.chunk(a.work, i).exists() for i in range(len(job.chunks))):
                    self.export(job)
                else:
                    todo.append(job)
            if set(a.datasets) == set(CLASSIC):
                for mode, source in sorted({(j.mode, j.source) for j in jobs}):
                    if any((j.mode, j.source) == (mode, source) for j in todo):
                        continue
                    for view in ("single", "multi"):
                        root = a.work / "results" / f"{view}-{source}-{mode}"
                        for task in ("detection", "localization"):
                            dest = root / (task + ".zip")
                            if not dest.exists():
                                pack(root / task, dest, task, a.root)
            if not todo:
                for job in jobs:
                    for p, sha in read(job.directory(a.work) / "checksums.json").items():
                        require(hash_file(a.work / p) == sha, "Changed output")
                if len(jobs) == len(CLASSIC) * 4:
                    write(
                        a.work / "CLASSIC_COMPLETE.json",
                        encode(
                            {
                                str(p.relative_to(a.work)): hash_file(p)
                                for p in sorted((a.work / "results").glob("*/*.zip"))
                            }
                        ),
                    )
                print("Complete", flush=True)
                return
            if not a.watch:
                raise RuntimeError("Waiting for " + ", ".join(j.name for j in todo))
            if (a.work / "PAUSE").exists():
                return
            time.sleep(30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "inputs", "work"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("model.pt"))
    p.add_argument("--rgb-weights", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--datasets", choices=CLASSIC, nargs="+", default=CLASSIC)
    p.add_argument("--mode", choices=("rgb", "rgbd", "both"), default="both")
    p.add_argument("--source", choices=("default", "multi", "both"), default="both")
    add_options(p)
    a = p.parse_args()
    if a.mode != "rgbd" and a.rgb_weights is None:
        p.error("Supply --rgb-weights for RGB")
    with (a.work / "export.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Exporter(a).run()


if __name__ == "__main__":
    main()
