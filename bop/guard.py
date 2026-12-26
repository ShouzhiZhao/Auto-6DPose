"""Prepare and export optional Localization checks against immutable detection CSVs."""

from collections import defaultdict
import io, csv, time
import cv2
import numpy as np
from auto6d import View
from auto6d.inputs import _rgb, depth_mm, classic
from auto6d.precision import recovery
from .common import HEADER, encode, read, digest, csv_rows, require


def requested(root, ds):
    needs = defaultdict(dict)
    for t in read(root / ds / "test_targets_bop19.json"):
        k = t["scene_id"], t["im_id"]
        needs[k][t["obj_id"]] = t["inst_count"]
    return needs


def key_of(o, r, t):
    return (int(o), *map(float, r.split()), *map(float, t.split()))


def slots(detection, baseline, support=None):
    """Restore original confidence on exactly the slots already chosen for export."""
    table = defaultdict(lambda: defaultdict(list))
    clocks = {}
    index = {}
    for s, i, o, q, r, t, dt in csv_rows(baseline):
        k = int(s), int(i)
        bank = table[k][int(o)]
        require(float(q) == 1.0 / (len(bank) + 1), "Unexpected rank score")
        bank.append(
            [None, np.fromstring(r, sep=" ").reshape(3, 3), np.fromstring(t, sep=" "), (r, t)]
        )
        index[k, key_of(o, r, t)] = None
        clocks[k] = float(dt)
    for blob in ([support, detection] if support is not None else [detection]):
        seen = {}
        for s, i, o, q, r, t, dt in csv_rows(blob):
            k = int(s), int(i)
            if blob is detection:
                clocks.setdefault(k, float(dt))
            if int(o) not in table[k]:
                continue
            token = (k, key_of(o, r, t))
            if token in index:
                seen[token] = max(seen.get(token, 0.0), float(q))
        index.update(seen)
    require(all(x is not None for x in index.values()), "Unbound localization row")
    for k, rows in table.items():
        for o, items in rows.items():
            for item in items:
                item[0] = index[k, key_of(o, *item[3])]
    return table, clocks


def observation(folder, cfg, mode):
    v = cfg
    depth = None
    if mode == "rgbd":
        raw = classic._image(folder / v["depth"], cv2.IMREAD_UNCHANGED)
        depth = depth_mm(raw, v["depth_scale"], raw.shape)
        require(depth is not None, "Expected depth")
    pool = recovery.proposal_pool(v["streams"], mode == "rgb")
    return recovery.Evidence(pool, v["K"], depth), depth


def work_id(frame_token, mode, requests):
    # Full ordered hypotheses, including scores, are required. Priority and
    # protection depend on the frame hypotheses and are applied only after inference.
    desc = [(x["target"], x["score"], x["seg"]) for x in requests]
    return digest(encode([frame_token, mode, desc]))


def plan_frame(key, old, needs, cat, ev, frame_token, mode):
    requests, protected, total = recovery.plan(needs, old, cat, ev)
    return dict(
        key=key,
        attempts=requests,
        trusted=protected,
        proposed=total,
        work=work_id(frame_token, mode, requests) if requests else None,
    )


def verify_frame(engine, folder, cfg, models, requests, *, depth=None):
    rgb = _rgb(classic._image(folder / cfg["rgb"], cv2.IMREAD_UNCHANGED))
    z = depth
    if "depth" in cfg and z is None:
        z = depth_mm(
            classic._image(folder / cfg["depth"], cv2.IMREAD_UNCHANGED),
            cfg["depth_scale"],
            rgb.shape[:2],
        )
        require(z is not None, "Missing target depth")
    view = View(
        rgb, classic._intrinsics(cfg["K"]), depth=z, frame_key=(cfg["scene_id"], cfg["image_id"])
    )
    return recovery.verify(engine, view, models, requests)


def output_row(writer, key, slots, clock):
    for o, bank in sorted(slots.items()):
        for j, item in enumerate(bank, 1):
            writer.writerow([*key, o, 1.0 / j, *item[3], clock])


def apply_plan(plan, needs, table, clocks, cat, fetch):
    before = io.StringIO(newline="")
    after = io.StringIO(newline="")
    a, b = (csv.writer(f, lineterminator="\n") for f in (before, after))
    for w in a, b:
        w.writerow(HEADER)
    audit = []
    for item in plan:
        k = tuple(item["key"])
        old = table[k]
        output_row(a, k, old, clocks[k])
        verified, dt = fetch(item) if item["work"] else ([], 0.0)
        tic = time.perf_counter()
        chosen, changes, count = recovery.select(needs[k], old, item["attempts"], verified, cat)
        overhead = item["prepare"] + dt + time.perf_counter() - tic
        output_row(b, k, chosen, clocks[k] + overhead)
        audit.append(
            dict(
                key=k,
                work=item["work"],
                trusted=item["trusted"],
                applied=changes,
                verified=count,
                candidates=len(item["attempts"]),
                inference=dt,
                extra=overhead,
            )
        )
    return before.getvalue().encode(), after.getvalue().encode(), audit
