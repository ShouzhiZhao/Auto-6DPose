"""Schedule complete observations on independent CUDA processes.

Run with python -m auto6d.batch --input a.json b.json --output results.jsonl
--checkpoint model.pt --devices 0,1. Resume with the same arguments after
removing the stop file. Finished tasks are validated against the *decoded*
observation, including external masks, depth and textured meshes.

--workers-per-device 2 is a throughput experiment for cards with at least
40 GiB free. It creates separate contexts and model copies and can slow down
an already saturated GPU. Measure completed observations per second.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import uuid

import numpy as np

from tools.crop_size import add_crop_size_argument

from . import _cli


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _log(event, **fields):
    print(_json(dict(event=event, **fields)).decode(), file=sys.stderr, flush=True)


def _devices(spec, visible):
    indices = [int(v) for v in spec.split(",")]
    if min(indices) < 0 or len(set(indices)) != len(indices):
        raise ValueError("Use distinct, nonnegative GPU indices")
    if visible is None:
        return list(map(str, indices))
    allowed = [v.strip() for v in visible.split(",")]
    if max(indices) >= len(allowed) or any(v in ("", "-1") for v in allowed):
        raise ValueError("GPU not exposed by CUDA_VISIBLE_DEVICES")
    cards = [allowed[i] for i in indices]
    if len(set(cards)) != len(cards):
        raise ValueError("Duplicate visible GPU")
    return cards


def _signature(args):
    """Hash the model and implementation once in the coordinator."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(
        _json(
            [
                args.optimize,
                args.crop_size,
                args.fast,
                args.calibration,
                args.no_recheck,
                args.no_polish,
                args.precision_graph,
                args.graph_cache_size,
                sys.version,
            ]
        )
    )
    files = [args.checkpoint, root / "MODEL.json", root / "DINOv3.json"]
    if args.rgb_weights:
        files.append(args.rgb_weights)
    for package in ("auto6d", "pose6d", "tools", ".deps_dino"):
        files.extend(
            sorted(
                p
                for p in (root / package).rglob("*")
                if p.suffix in {".py", ".json", ".cu", ".cpp", ".h"} and p.is_file()
            )
        )
    for path in files:
        with path.open("rb") as src:
            h.update(_json([path.name, os.fstat(src.fileno()).st_size]))
            while chunk := src.read(8 << 20):
                h.update(chunk)
    return h.hexdigest()


def _fingerprint(obs, path, signature):
    """Hash data seen by predict(), not file sizes, mtimes or model IDs alone."""
    h = hashlib.sha256(_json([signature, str(path), obs.detector_seconds]))

    def array(value):
        if value is None:
            h.update(b"null")
            return
        x = np.ascontiguousarray(value)
        if x.dtype.hasobject:
            raise ValueError("Object arrays cannot be fingerprinted")
        h.update(_json([x.shape, x.dtype.str]))
        h.update(memoryview(x).cast("B"))

    for v in obs.views:
        h.update(_json([v.frame_key, v.clock, len(v.detections)]))
        for item in (v.rgb, v.depth, v.K, v.view_to_ref):
            array(item)
        for d in v.detections:
            h.update(_json([d.oid, d.score, d.source, d.instance]))
            array(d.mask)
    for oid, (mesh, info) in obs.models.items():
        visual = mesh.visual
        h.update(_json([oid, info, visual.kind]))
        for item in (mesh.vertices, mesh.faces, mesh.face_normals, mesh.vertex_normals):
            array(item)
        if visual.kind == "vertex":
            array(visual.vertex_colors)
        elif visual.kind == "texture":
            array(visual.uv)
            im = getattr(visual.material, "image", None)
            array(im.convert("RGB") if im is not None else None)
    return h.hexdigest()


def _part(work, i):
    return work / f"{i:09d}.part"


def _commit(file, record):
    raw = _json(record)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(hashlib.sha256(raw).hexdigest().encode() + b"\n" + raw)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, file)
        finally:
            tmp.unlink(missing_ok=True)


def _read(file):
    checksum, raw = file.read_bytes().split(b"\n", 1)
    if checksum != hashlib.sha256(raw).hexdigest().encode():
        raise ValueError(f"Damaged result {file}")
    return json.loads(raw)


def _prefetch(indices, prepare, ahead):
    """One loader thread, with at most 'ahead' decoded inputs beside the active one."""
    if not ahead:
        yield from map(prepare, indices)
        return
    with ThreadPoolExecutor(max_workers=1) as loader:
        tasks = deque()
        try:
            for i in indices:
                tasks.append(loader.submit(prepare, i))
                if len(tasks) > ahead:
                    yield tasks.popleft().result()
            while tasks:
                yield tasks.popleft().result()
        finally:
            for task in tasks:
                task.cancel()


def _allocator(cuda, gpu, workers):
    if workers == 2:
        free, _ = cuda.mem_get_info(0)
        if free < 40 * (1 << 30):
            raise RuntimeError(
                f"GPU {gpu} has {free / (1 << 30):.2f} GiB free. Two workers require "
                "at least 40 GiB free. Retry with --workers-per-device 1."
            )
        cuda.set_per_process_memory_fraction(0.42, 0)


def _cuda(args, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    import cv2
    import trimesh
    from auto6d import Auto6DPose, load

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Could not isolate GPU {gpu}")
    torch.cuda.set_device(0)
    _allocator(torch.cuda, gpu, args.workers_per_device)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    runtime = [
        torch.__version__,
        torch.version.cuda,
        torch.backends.cudnn.version(),
        torch.cuda.get_device_name(),
        torch.cuda.get_device_capability(),
        np.__version__,
        cv2.__version__,
        trimesh.__version__,
    ]

    def build():
        return Auto6DPose(
            args.checkpoint,
            device="cuda:0",
            optimize=args.optimize,
            precision_graph=args.precision_graph,
            graph_cache_size=args.graph_cache_size,
            crop_size=args.crop_size,
            rgb_weights=args.rgb_weights,
        )

    return load, build, runtime


def _worker(args, slot, gpu, counter, stop, starting, factory):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()
    load, build, runtime = factory(args, gpu)
    session = uuid.uuid4().hex
    model = None

    def event(name, **fields):
        _log(name, gpu=gpu, worker=slot, **fields)

    def stopped():
        if args.stop_file.exists() or not parent.is_alive():
            stop.set()
        return stop.is_set()

    def indices():
        i = slot
        while i < len(args.paths) and not stopped():
            yield i
            with counter.get_lock():
                i = counter.value
                counter.value += 1

    def prepare(i):
        start = time.monotonic()
        path = args.paths[i]
        try:
            obs, calibration = _cli.decode(args, path, load)
            key = _fingerprint(obs, path, [args.signature, runtime, calibration])
        except Exception as err:
            raise RuntimeError(f"Loading input {i} at {path}") from err
        return i, obs, key, calibration, time.monotonic() - start

    event("ready", runtime=runtime)
    # Check the free memory of every context before any worker loads weights.
    # A failed preflight causes the parent to cancel all waiting peers.
    if starting is not None:
        with starting.get_lock():
            starting.value -= 1
        while starting.value and not stopped():
            stop.wait(0.1)
    for i, obs, key, calibration, load_s in _prefetch(
        indices(), prepare, args.prefetch
    ):
        if stopped():
            break
        file = _part(args.work_dir, i)
        if file.is_file():
            try:
                rec = _read(file)
                if rec["key"] == key and rec["index"] == i:
                    event("reused", index=i)
                    del obs
                    continue
            except (ValueError, KeyError, TypeError):
                event("damaged", index=i)
        if model is None:
            start = time.monotonic()
            model = build()
            setup = time.monotonic() - start
            event("model", setup_seconds=setup)
        start = time.monotonic()
        event("start", index=i, input=str(args.paths[i]))
        result = _cli.predict(model, obs, args, calibration)
        elapsed = time.monotonic() - start
        del obs
        _commit(
            file,
            dict(
                index=i,
                key=key,
                session=session,
                gpu=gpu,
                setup=setup,
                load=load_s,
                wall=elapsed,
                result=result,
            ),
        )
        event("saved", index=i, load_seconds=load_s, predict_seconds=elapsed)


def _publish(args):
    paths = [_part(args.work_dir, i) for i in range(len(args.paths))]
    counts = Counter(_read(p)["session"] for p in paths)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as out:
        for i, p in enumerate(paths):
            rec = _read(p)
            if rec["index"] != i:
                raise ValueError(f"Unexpected result index in {p}")
            result = dict(
                rec["result"],
                index=i,
                load_seconds=rec["load"],
                wall_seconds=rec["wall"],
                setup_seconds_share=rec["setup"] / counts[rec["session"]],
            )
            out.write(_json(result) + b"\n")
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, args.output)


def run(args, factory=_cuda):
    """Use spawn, even on Linux. Never copy initialized CUDA contexts via fork."""
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if args.stop_file.exists():
        return 75
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        args.signature = _signature(args)
        ctx = mp.get_context("spawn")
        cards = (args.cards * args.workers_per_device)[: len(args.paths)]
        starting = ctx.Value("i", len(cards)) if args.workers_per_device == 2 else None
        _log(
            "pool",
            workers=len(cards),
            workers_per_device=args.workers_per_device,
            prefetch_per_worker=args.prefetch,
        )
        counter, cancel = ctx.Value("Q", len(cards)), ctx.Event()
        processes = {}
        interrupted = False

        def request_stop(*_):
            nonlocal interrupted
            interrupted = True

        previous = {
            s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)
        }
        failed = False
        try:
            for slot, gpu in enumerate(cards):
                p = ctx.Process(
                    target=_worker,
                    args=(args, slot, gpu, counter, cancel, starting, factory),
                )
                p.start()
                processes[p.sentinel] = p
            while processes:
                for fd in wait(processes, timeout=0.5):
                    p = processes.pop(fd)
                    p.join()
                    failed |= p.exitcode != 0
                if interrupted or failed or args.stop_file.exists():
                    cancel.set()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if processes:
                cancel.set()
                for p in processes.values():
                    p.join()
        if cancel.is_set():
            _log("failed" if failed else "stopped", work_dir=str(args.work_dir))
            return 1 if failed else 75
        _publish(args)
        _log(
            "complete",
            frames=len(args.paths),
            elapsed_seconds=time.monotonic() - start,
            output=str(args.output),
        )
        return 0


def parse(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m auto6d.batch", description=__doc__, allow_abbrev=False
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", nargs="+", type=Path)
    group.add_argument(
        "--manifest", type=Path, help="one nonempty path per line, relative to manifest"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "model.pt",
    )
    p.add_argument("--rgb-weights", type=Path)
    _cli.add_modes(p)
    p.add_argument("--no-optimize", action="store_false", dest="optimize")
    add_crop_size_argument(p)
    p.add_argument("--devices", default="0", help="indices within CUDA_VISIBLE_DEVICES")
    p.add_argument(
        "--workers-per-device",
        type=int,
        choices=(1, 2),
        default=1,
        help="default 1. Two workers are experimental and require 40 GiB free per card "
        "with a PyTorch allocator cap of 42%% per process.",
    )
    p.add_argument("--prefetch", type=int, choices=range(5), default=1)
    p.add_argument("--work-dir", type=Path, help="default <output>.parts")
    p.add_argument("--stop-file", type=Path, help="default <work-dir>/STOP")
    args = p.parse_args(argv)
    _cli.validate_modes(p, args)
    args.paths = args.input or [
        args.manifest.parent / v.strip()
        for v in args.manifest.read_text().splitlines()
        if v.strip()
    ]
    if not args.paths:
        p.error("Empty manifest")
    try:
        args.cards = _devices(args.devices, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as err:
        p.error(str(err))
    args.work_dir = args.work_dir or Path(str(args.output) + ".parts")
    args.stop_file = args.stop_file or args.work_dir / "STOP"
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse()))
