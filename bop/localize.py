"""Convert sealed Classic detections into independently scored localization estimates."""

import argparse
from collections import defaultdict
import csv, io, time
from pathlib import Path
from .common import CLASSIC, HEADER, member, require, read, write, csv_rows
from auto6d.precision.selection import distinct, select, Pose


def load_table(blob, meta):
    rows = defaultdict(list)
    times = {}
    for scene, im, o, q, r, t, dt in csv_rows(blob):
        key = (int(scene), int(im))
        times[key] = float(dt)
        rows[key].append(Pose.from_values(int(o), float(q), r.split(), t.split(), meta[o]))
    for a in rows.values():
        a.sort(key=lambda p: -p.score)
    return rows, times


def localize(root, ds, raw, policy, prior=None, prior_base=None, subset=False):
    start = time.perf_counter()
    base = root / ds
    models = base / ("models_cad" if (base / "models_cad/models_info.json").is_file() else "models")
    meta = read(models / "models_info.json")
    requests = defaultdict(dict)
    for obj in read(base / "test_targets_bop19.json"):
        key = obj["scene_id"], obj["im_id"]
        oid, n = obj["obj_id"], obj["inst_count"]
        require(
            oid not in requests[key] and type(n) == int and n > 0 and str(oid) in meta,
            "Invalid localization request",
        )
        requests[key][oid] = n
    rows, clocks = load_table(raw, meta)
    require(
        rows and rows.keys() <= requests.keys() and (subset or rows.keys() == requests.keys()),
        "Unexpected frame set; partial runs require --subset",
    )
    use_prior = policy in ("fill", "guard")
    if use_prior:
        require(
            prior is not None and prior_base is not None,
            "Need both same-source single-image support tables",
        )
        fallback, late = load_table(prior, meta)
        original, early = load_table(prior_base, meta)
        require(
            rows.keys() <= early.keys() and late.keys() <= early.keys(), "Missing prior detections"
        )
        for k in rows.keys() - late.keys():
            require(not any(p.oid in requests[k] for p in original[k]), "Incomplete prior poses")
            late[k] = early[k]
    fixed = (time.perf_counter() - start) / len(rows)
    text = io.StringIO(newline="")
    w = csv.writer(text, lineterminator="\n")
    w.writerow(HEADER)
    for key in sorted(rows):
        tic = time.perf_counter()
        needs = requests[key]
        extra = 0.0
        if policy == "distinct":
            slots = distinct(rows[key], needs)
        elif use_prior:
            extra = late[key] - early[key]
            require(extra >= 0, "Support time regressed")
            slots, _, _ = select(rows[key], needs, fallback[key], original[key], policy)
        else:
            raise ValueError(policy)
        dt = clocks[key] + extra + fixed + (time.perf_counter() - tic)
        for o in sorted(slots):
            require(len(slots[o]) <= needs[o], "Excess instance count")
            for j, pose in enumerate(slots[o], 1):
                w.writerow([*key, o, 1.0 / j, " ".join(pose.R), " ".join(pose.t), dt])
    return text.getvalue().encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=CLASSIC, required=True)
    for k in ("root", "detection", "output", "prior", "prior-base"):
        p.add_argument("--" + k, type=Path, required=k in ("root", "detection", "output"))
    p.add_argument("--policy", choices=("distinct", "fill", "guard"), required=True)
    p.add_argument(
        "--subset", action="store_true", help="Process only frames of a partial Detection CSV"
    )
    a = p.parse_args()
    get = lambda path: member(path, a.dataset) if path else None
    write(
        a.output,
        localize(
            a.root,
            a.dataset,
            get(a.detection),
            a.policy,
            get(a.prior),
            get(a.prior_base),
            a.subset,
        ),
    )


if __name__ == "__main__":
    main()
