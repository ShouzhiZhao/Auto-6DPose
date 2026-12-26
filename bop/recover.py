"""Export Classic Localization from existing Detection tables and prepared observations."""

import argparse
from pathlib import Path
from time import perf_counter

from auto6d.precision import recovery
from .common import CLASSIC, csv_rows, digest, encode, member, read, require, write
from .guard import apply_plan, observation, plan_frame, requested, slots, verify_frame
from .localize import localize
from .unified.classic import Job, Worker, view_config


def add_options(parser):
    parser.add_argument(
        "--recovery",
        choices=("fill", "off"),
        default="fill",
        help="Append verified CAD matches to missing Localization slots only, or disable",
    )


def filled(needs, bank):
    return all(len(bank.get(oid, ())) >= n for oid, n in needs.items())


class Session:
    """One model and one ordered verification cache per pair of view exports."""

    def __init__(self, args, job, worker=None):
        self.args, self.job, self.worker = args, job, worker
        self.engine = None
        self.cache = {}

    def infer(self, cfg, depth, requests):
        import torch

        if self.engine is None:
            if self.worker is None:
                self.worker = Worker(self.args)
            self.worker.select(self.job)
            color = self.worker.solver.color
            weights = self.args.rgb_weights if self.job.mode == "rgb" else None
            self.engine = recovery.verifier(
                self.worker.engine, weights, color.metric if color is not None else None
            )
        start = perf_counter()
        poses = verify_frame(
            self.engine, self.args.inputs, cfg, self.worker.models, requests, depth=depth
        )
        torch.cuda.synchronize(self.engine.device)
        require(not self.worker.graph.stats.get("mismatches", 0), "Graph verification failed")
        return poses, perf_counter() - start

    def run(self, detection, baseline, support=None):
        """Keep raw order and all ranks, including on frames with no usable new masks."""
        if self.args.recovery == "off":
            return baseline, []
        require(self.args.recovery == "fill", "Unsupported recovery policy")
        start = perf_counter()
        a, job = self.args, self.job
        base = a.root / job.ds
        info = base / "models_cad/models_info.json"
        cat = recovery.catalog(read(info if info.is_file() else base / "models/models_info.json"))
        inventory = requested(a.root, job.ds)
        old, clocks = slots(detection, baseline, support)
        keys = sorted(clocks)
        require(keys and set(keys) <= inventory.keys(), "Unexpected Detection frame")
        fixed = (perf_counter() - start) / len(keys)

        # Do not retain a dataset of decoded images. Process one frame at a time.
        def frames():
            for k in keys:
                tic = perf_counter()
                needs = inventory[k]
                item = dict(key=k, attempts=[], work=None, trusted=[])
                if not filled(needs, old[k]):
                    cfg = view_config(a.inputs, job, k)
                    ev, z = observation(a.inputs, cfg, job.mode)
                    item = plan_frame(k, old[k], needs, cat, ev, digest(encode(cfg)), job.mode)
                    token = item["work"]
                    # Each distinct ordered group is checked intact, preserving competition
                    # between hypotheses. A cached match keeps its standalone inference time.
                    item["prepare"] = fixed + perf_counter() - tic
                    if token and token not in self.cache:
                        self.cache[token] = self.infer(cfg, z, item["attempts"])
                else:
                    item["prepare"] = fixed + perf_counter() - tic
                yield item

        before, after, audit = apply_plan(
            frames(), inventory, old, clocks, cat, lambda item: self.cache[item["work"]]
        )
        require(
            [r[:6] for r in csv_rows(before)] == [r[:6] for r in csv_rows(baseline)],
            "Baseline changed on import",
        )
        return after, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=CLASSIC)
    p.add_argument("--mode", required=True, choices=("rgb", "rgbd"))
    p.add_argument("--source", required=True, choices=("default", "multi"))
    for key in ("root", "inputs", "output", "detection"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--support-detection", type=Path, help="For MV, same-source SV Detection")
    p.add_argument("--weights", type=Path, default=Path("model.pt"))
    p.add_argument("--rgb-weights", type=Path)
    p.add_argument("--subset", action="store_true")
    add_options(p)
    a = p.parse_args()
    if a.mode == "rgb" and a.recovery == "fill" and not a.rgb_weights:
        p.error("RGB recovery requires --rgb-weights")
    job = Job(a.dataset, a.source, a.mode)
    raw = member(a.detection, job.ds)
    sv = member(a.support_detection, job.ds) if a.support_detection else None
    baseline = localize(a.root, job.ds, sv if sv is not None else raw, "distinct", subset=a.subset)
    if sv is not None:
        baseline = localize(a.root, job.ds, raw, "fill", baseline, sv, subset=a.subset)
    session = Session(a, job)
    result, audit = session.run(raw, baseline, sv)
    report = dict(
        dataset=job.ds,
        mode=job.mode,
        source=job.source,
        recovery=a.recovery,
        detection=digest(raw),
        support=digest(sv) if sv is not None else None,
        localization=digest(result),
        frames=audit,
    )
    a.output.mkdir(exist_ok=False, parents=True)
    write(a.output / f"Auto6DPose_{job.ds}-test.csv", result)
    write(a.output / "recovery.json", encode(report))
    print("Added", sum(len(r["applied"]) for r in audit), "verified estimates")


if __name__ == "__main__":
    main()
