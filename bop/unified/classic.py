"""Distributed Classic inference. The dispatcher owns names, paths, timing and frame order."""

from dataclasses import dataclass
from functools import lru_cache
import json, os, tempfile, time, zlib
from ..common import (
    HERE,
    read,
    require,
    digest,
    hash_file,
    encode,
    write,
    pose_fields,
    inference_digest,
)
from .observations import prepare_view, packet, detector_time

SIZE = 5


def code_id(mode):
    return inference_digest(
        "classic.json", "tables.py", "unified/classic.py", "unified/observations.py", mode=mode
    )


@lru_cache(maxsize=1)
def catalog():
    return read(HERE / "classic.json")


@dataclass(frozen=True)
class Job:
    ds: str
    source: str
    mode: str

    @property
    def name(self):
        return f"{self.ds}-{self.source}-{self.mode}"

    @property
    def keys(self):
        return sorted(map(tuple, catalog()[self.ds]["frames"]))

    @property
    def chunks(self):
        return [self.keys[k : k + SIZE] for k in range(0, len(self.keys), SIZE)]

    def directory(self, work):
        return work / "blocks" / self.name

    def chunk(self, work, i):
        return self.directory(work) / f"{i:04d}.z"

    def table(self, work, view, task):
        return (
            work
            / "results"
            / f"{view}-{self.source}-{self.mode}"
            / task
            / f"Auto6DPose_{self.ds}-test.csv"
        )


def atomic_replace(dest, blob):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(blob)
    os.replace(tmp.name, dest)


def save(path, record, final=False):
    data = encode(record)
    blob = digest(data).encode() + zlib.compress(data, 2)
    if final:
        write(path, blob)
    else:
        atomic_replace(path, blob)


def load(path):
    raw = path.read_bytes()
    body = zlib.decompress(raw[64:])
    require(digest(body).encode() == raw[:64], f"Damaged block {path}")
    return json.loads(body)


def poses(items):
    rows = []
    for p in items:
        oid, score, r, t = pose_fields(p)
        rows.append([oid, score, list(map(float, r.split())), list(map(float, t.split()))])
    require(rows, "Empty prediction")
    return rows


def view_config(inputs, job, key):
    s, i = key
    path = inputs / f"{job.ds}-{s}-{i}.json"
    cfg = packet(read(path), job.mode, job.source)
    require((cfg["scene_id"], cfg["image_id"]) == key, "Wrong sensor key")
    pins = catalog()[job.ds]["images"][f"{s}/{i}"]
    for field, pin in zip(("rgb", "depth"), pins):
        if field in cfg:
            require(hash_file(inputs / cfg[field]) == pin, f"Changed {field} at {key}")
    return cfg


class Worker:
    """One frozen pose network on a single accelerator, reusable across all jobs."""

    def __init__(self, args):
        from auto6d import Auto6DPose
        import cv2, torch
        from auto6d.precision.packed_runtime import enable

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.args = args
        require(
            hash_file(args.weights) == read(HERE.parent / "MODEL.json")["sha256"],
            "Checkpoint mismatch",
        )
        self.engine = Auto6DPose(args.weights)
        self.graph = enable(self.engine, check_every=64)
        self.models = self.solver = self.active = None
        self.versions = {}

    def select(self, job):
        from ..tables import read_models
        from auto6d.precision import PrecisionSolver
        import gc, torch

        identity = job.ds, job.mode
        if self.active != identity:
            for name, sha in catalog()[job.ds]["assets"].items():
                require(hash_file(self.args.root / job.ds / name) == sha, "CAD hash mismatch")
            self.solver = self.models = None
            self.engine.clear_cache()
            gc.collect()
            torch.cuda.empty_cache()
            self.models = read_models(self.args.root, job.ds)
            self.solver = PrecisionSolver(
                self.engine,
                self.models,
                rgb_weights=self.args.rgb_weights,
                require_da3=job.mode == "rgb",
            )
            self.active = identity
        if job.mode not in self.versions:
            self.versions[job.mode] = code_id(job.mode)
        return self.versions[job.mode]

    def process(self, job, index):
        import torch

        keys = job.chunks[index]
        target = job.chunk(self.args.work, index)
        pending = target.with_suffix(".pending")
        version = self.select(job)
        doc = load(pending) if pending.exists() else dict(code=version, job=job.name, rows=[])
        require(doc["code"] == version and doc["job"] == job.name, "Incompatible partial block")
        for n, key in enumerate(keys):

            t = time.monotonic()
            cfg = view_config(self.args.inputs, job, key)
            h = digest(encode(cfg))
            if n < len(doc["rows"]):
                require(doc["rows"][n]["input"] == h, "Partial result has different input")
                continue
            v = prepare_view(self.args.inputs, cfg, job.mode)
            final, base, trace = self.solver.frame(v)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            item = dict(
                key=key,
                input=h,
                masks=len(v.detections),
                stack=trace.get("ensemble", trace["kernel"]),
                seconds=elapsed,
                upstream=detector_time(cfg),
                single=poses(final),
                base=poses(base),
            )
            doc["rows"].append(item)
            save(pending, doc)
            print(
                "frame",
                job.name,
                key,
                len(v.detections),
                len(final),
                round(elapsed, 3),
                dict(self.graph.stats),
                flush=True,
            )
            require(not self.graph.stats.get("mismatches", 0), "CUDA graph mismatch")
        save(target, doc, final=True)
        pending.unlink(missing_ok=True)

    def fuse(self, job, s, items):
        import torch

        self.select(job)

        def view(key):
            cfg = view_config(self.args.inputs, job, key)
            require(digest(encode(cfg)) == items[key]["input"], "Changed scene input")
            return prepare_view(self.args.inputs, cfg, job.mode)

        base = {k: list(map(tuple, x["base"])) for k, x in items.items()}
        single = {k: list(map(tuple, x["single"])) for k, x in items.items()}
        start = time.monotonic()
        out, _, _ = self.solver.fuse(job.mode, base, single, view)
        torch.cuda.synchronize()
        dt = time.monotonic() - start
        require(out.keys() == single.keys(), "Missing scene outputs")
        rows = [
            [
                k,
                [
                    [int(o), float(q), list(map(float, r)), list(map(float, t))]
                    for o, q, r, t in out[k]
                ],
            ]
            for k in sorted(out)
        ]
        print("scene", job.name, s, len(rows), round(dt, 3), flush=True)
        return dict(rows=rows, elapsed=dt)
