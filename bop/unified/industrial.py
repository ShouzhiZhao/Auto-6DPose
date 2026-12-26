"""Industrial Detection with one anonymous solver and calibrated camera groups.

The detector choice is consumed by prepare(). The solver never receives the
dataset, detector, run configuration, or group ID. The cache has one SQLite
file per independent worker and permits restarts at a group boundary.
"""

import argparse
from contextlib import ExitStack, closing
import csv
import io
import itertools
import json
from pathlib import Path
import sqlite3
import time
import zipfile
import zlib
from ..common import (
    INDUSTRIAL,
    HEADER,
    require,
    write,
    pose_fields,
    read,
    encode,
    digest,
    hash_file,
    inference_digest,
    HERE,
)

SOURCES = ("multi", "default")
MODES = ("rgbd", "rgb")
VIEWS = ("multi", "single")


def prepare(dataset, masks, frame, index, single, default, rgbd):
    """Only upstream 2D observations and camera availability depend on the input option."""
    from ..industrial.stream import observations
    from auto6d import Observation, Detection
    from dataclasses import replace

    db, models = dataset
    obs, extra = observations(db, models, masks, frame, index, single, default, rgbd)
    views = []
    for k, v in enumerate(obs.views):
        proposals = list(v.detections)
        if not k:
            proposals.extend(extra)
        views.append(
            replace(
                v,
                detections=[Detection(d.oid, d.mask, d.score) for d in proposals],
                frame_key=(0, 0),
                clock={},
            )
        )
    require(obs.detector_seconds >= 0, "Missing proposal time")
    return Observation(views, obs.models), float(obs.detector_seconds)


def code_id():
    return inference_digest("industrial", "unified/industrial.py")


def name(views, source, mode):
    return f'Industrial-{views.title()}-{"Multi2D" if source=="multi" else "CNOSPrompt"}-{mode.upper()}'


def setup(a, session):
    from ..industrial.images import Industrial
    from ..industrial.models import meshes

    pin = read(HERE / "industrial/inputs.json")
    checkpoint = read(HERE.parent / "MODEL.json")["sha256"]
    if not a.merge_only:
        require(hash_file(a.weights) == checkpoint, "Checkpoint mismatch")
    version = code_id()
    for ds in a.datasets:
        database = session.enter_context(Industrial(ds, "test", a.root, a.inputs / "detections"))
        database.reference_boxes(database.groups[0])
        require(database.detector_sha256 == pin[ds]["boxes"], "Wrong boxes")
        path = a.inputs / f"{ds}-masks.zip"
        require(hash_file(path) == pin[ds]["archive"], "Wrong proposal packets")
        masks = session.enter_context(zipfile.ZipFile(path))
        frames = json.loads(masks.read("frames.json"))
        require(
            [r["key"] for r in frames] == [list(g.key) for g in database.groups],
            "Camera roster mismatch",
        )
        # BOP split archives can be hundreds of gigabytes. Bind to each member's
        # CRC, native length and name, then check image bytes in the input reader.
        sensors = digest(encode([(m.filename, m.CRC, m.file_size) for m in database._z.infolist()]))
        binding = digest(
            encode([ds, version, sensors, database.manifest_sha256, checkpoint, pin[ds], a.packed])
        )
        yield ds, (database, meshes(ds, root=a.root)), masks, frames, binding


def filename(a, index):
    return a.work / f"shard-{index:04d}-of-{a.shards:04d}.sqlite"


def open_db(path, readonly=False):
    if readonly:
        return sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=30)
    path.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA journal_mode=TRUNCATE")
    db.execute("""CREATE TABLE IF NOT EXISTS records (
        dataset TEXT, config TEXT, idx INTEGER, binding TEXT, checksum TEXT, payload BLOB,
        seconds REAL, rows INTEGER, ended REAL, PRIMARY KEY(dataset,config,idx))""")
    db.commit()
    return db


def fetch(db, k, binding):
    row = db.execute(
        "SELECT binding,checksum,payload FROM records WHERE dataset=? AND config=? AND idx=?", k
    ).fetchone()
    if row is None:
        return None
    version, sha, blob = row
    require(binding == version and digest(blob) == sha, f"Incompatible or corrupt result {k}")
    value = json.loads(zlib.decompress(blob))
    require(value["id"] == list(k) and value["rows"] and value["time"] > 0, f"Invalid record {k}")
    return value


def configs(a):
    return list(itertools.product(a.views, a.source, a.mode))


def worker(a):
    import cv2, torch
    from auto6d import Auto6DPose
    from auto6d.precision.rig import GroupCache, predict

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    engine = None
    graph = None
    with ExitStack() as ctx:
        db = ctx.enter_context(closing(open_db(filename(a, a.shard))))
        for ds, data, masks, frames, binding in setup(a, ctx):
            indices = list(range(len(frames))) if not a.index else sorted(a.index)
            require(
                indices
                and len(indices) == len(set(indices))
                and min(indices) >= 0
                and max(indices) < len(frames),
                "Invalid index",
            )
            for i in indices:
                if i % a.shards != a.shard:
                    continue
                cache = None
                for v, s, m in configs(a):
                    if (a.work / "PAUSE").exists():
                        return
                    key = (ds, name(v, s, m), i)
                    if fetch(db, key, binding):
                        continue
                    if engine is None:
                        engine = Auto6DPose(a.weights)
                        if a.packed:
                            from auto6d.precision.packed_runtime import enable

                            graph = enable(engine, check_every=64)
                    print("begin", *key, time.time(), flush=True)
                    start = time.perf_counter()
                    obs, upstream = prepare(
                        data, masks, frames[i], i, v == "single", s == "default", m == "rgbd"
                    )
                    if cache is None:
                        cache = GroupCache(engine, obs.models)
                    poses, stats = predict(engine, obs, cache)
                    require(poses, f"No valid pose for camera group {key}")
                    rows = [pose_fields(p) for p in poses]
                    elapsed = time.perf_counter() - start
                    payload = dict(
                        id=key,
                        key=frames[i]["key"],
                        rows=rows,
                        time=elapsed + upstream + stats["shared_seconds"],
                        seconds=elapsed,
                        upstream=upstream,
                        stats=stats,
                    )
                    blob = zlib.compress(encode(payload), 3)
                    with db:
                        db.execute(
                            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)",
                            (*key, binding, digest(blob), blob, elapsed, len(rows), time.time()),
                        )
                    print(
                        "done",
                        *key,
                        len(rows),
                        round(elapsed, 3),
                        stats,
                        dict(graph.stats) if graph is not None else {},
                        flush=True,
                    )
                    del obs, poses


def merge(a):
    with ExitStack() as ctx:
        db = [ctx.enter_context(closing(open_db(filename(a, i), True))) for i in range(a.shards)]
        manifest = {}
        for ds, (catalog, models), _, frames, binding in setup(a, ctx):
            for opts in configs(a):
                config = name(*opts)
                text = io.StringIO(newline="")
                writer = csv.writer(text, lineterminator="\n")
                writer.writerow(HEADER)
                count = 0
                for i, frame in enumerate(frames):
                    k = (ds, config, i)
                    value = fetch(db[i % a.shards], k, binding)
                    require(
                        value and value["key"] == frame["key"], f"Unfinished or incorrect group {k}"
                    )
                    for o, q, r, t in value["rows"]:
                        require(o in models, "Unknown CAD")
                        pose_fields(dict(obj_id=o, score=q, R=r.split(), t=t.split()))
                        writer.writerow([*frame["key"], o, q, r, t, value["time"]])
                        count += 1
                blob = text.getvalue().encode()
                write(a.output / config / f"Auto6DPose_{ds}-test.csv", blob)
                manifest.setdefault(config, {})[ds] = dict(
                    frames=len(frames), rows=count, sha256=digest(blob)
                )
                print(config, ds, len(frames), count, flush=True)
        if set(a.datasets) == set(INDUSTRIAL):
            for config in manifest:
                data = io.BytesIO()
                with zipfile.ZipFile(data, "w") as z:
                    for ds in INDUSTRIAL:
                        file = a.output / config / f"Auto6DPose_{ds}-test.csv"
                        z.writestr(
                            zipfile.ZipInfo(file.name),
                            file.read_bytes(),
                            compress_type=zipfile.ZIP_DEFLATED,
                        )
                write(a.output / (config + ".zip"), data.getvalue())
        write(a.output / "complete.json", encode(dict(code=code_id(), sets=manifest)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "inputs", "work"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--weights", type=Path, default=Path("model.pt"))
    p.add_argument("--datasets", nargs="+", choices=INDUSTRIAL, default=INDUSTRIAL)
    p.add_argument("--source", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    p.add_argument("--index", nargs="+", type=int, help="Zero-based camera groups of a single dataset")
    p.add_argument("--packed", action="store_true", help="Use checked CUDA graph replay")
    p.add_argument("--shard", default=0, type=int)
    p.add_argument("--shards", default=1, type=int)
    p.add_argument("--merge-only", action="store_true")
    a = p.parse_args()
    for group in (a.datasets, a.views, a.source, a.mode):
        require(len(set(group)) == len(group), "Duplicate value")
    require(0 <= a.shard < a.shards, "Invalid shard index")
    require(
        not a.index or (not a.output and len(a.datasets) == 1), "Subsets are written to the cache only"
    )
    require(not a.merge_only or a.output, "Specify --output to export")
    require(not a.output or a.shards == 1 or a.merge_only, "Merge all shards separately")
    if not a.merge_only:
        worker(a)
    if a.output:
        merge(a)


if __name__ == "__main__":
    main()
