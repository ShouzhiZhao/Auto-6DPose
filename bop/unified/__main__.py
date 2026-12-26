"""Run Classic on one or many GPUs. One process per visible CUDA device, same shared --work."""

import argparse
import fcntl
import time
from pathlib import Path
from ..common import CLASSIC, write, encode
from .classic import Worker, Job, code_id, SIZE

ORDER = ("icbin", "lmo", "tudl", "tless", "ycbv", "hb", "itodd")


def queue():
    tasks = []
    for source in ("multi", "default"):
        for mode in ("rgbd", "rgb"):
            for ds in ORDER:
                job = Job(ds, source, mode)
                tasks.extend((job, i) for i in range(len(job.chunks)))
    return tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "inputs", "work"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("model.pt"))
    p.add_argument("--rgb-weights", type=Path)
    p.add_argument("--datasets", choices=CLASSIC, nargs="+", default=CLASSIC)
    p.add_argument("--mode", choices=("rgb", "rgbd", "both"), default="both")
    p.add_argument("--source", choices=("default", "multi", "both"), default="both")
    p.add_argument("--stop-after", type=int)
    a = p.parse_args()
    if a.mode != "rgbd" and a.rgb_weights is None:
        p.error("Supply --rgb-weights for color-only inference")
    a.work.mkdir(exist_ok=True, parents=True)
    jobs = queue()
    selected = [
        (n, j, i)
        for n, (j, i) in enumerate(jobs)
        if j.ds in a.datasets and a.mode in ("both", j.mode) and a.source in ("both", j.source)
    ]
    for mode in sorted({j.mode for _, j, _ in selected}):
        write(
            a.work / f"{mode}-solver.json", encode(dict(code=code_id(mode), size=SIZE, order=ORDER))
        )
    print("planned", len(selected), "blocks", flush=True)
    worker = None
    count = 0
    finished = set()
    with (a.work / "active.lock").open("ab") as lock:
        while not (a.work / "PAUSE").exists():
            progress = False
            for n, j, i in selected:
                if n in finished:
                    continue
                target = j.chunk(a.work, i)
                if target.is_file():
                    finished.add(n)
                    continue
                try:
                    fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, n)
                except BlockingIOError:
                    continue
                try:
                    if not target.exists():
                        if worker is None:
                            worker = Worker(a)
                        print("start", j.name, i, flush=True)
                        worker.process(j, i)
                        print("commit", j.name, i, flush=True)
                        count += 1
                    progress = True
                    finished.add(n)
                finally:
                    fcntl.lockf(lock, fcntl.LOCK_UN, 1, n)
                if (a.work / "PAUSE").exists() or (a.stop_after and count >= a.stop_after):
                    return
            if len(finished) == len(selected):
                print("Complete", flush=True)
                return
            if not progress:
                time.sleep(15)


if __name__ == "__main__":
    main()
