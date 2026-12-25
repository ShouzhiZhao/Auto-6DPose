"""Only transfer scale across sites when rendered and observed appearance agree."""

import numpy as np
import math
from collections import defaultdict
from . import registration
from . import surface


def align(obs, rows, dev, local_rows, trace):
    matches, stats = registration.register(obs, rows, dev)
    trace["registration"] = stats
    geom = trace["measurements"]
    local, visible, high = [
        trace["biases"][k] for k in ("local", "observed", "supported")
    ]
    votes = defaultdict(list)
    for i, (p, r, info) in enumerate(zip(rows, matches, geom, strict=True)):
        if p["score"] < 0.16 or p["obj_id"] not in local or info[2] <= 0:
            continue
        delta = (r["t"][2] - p["t"][2]) / 0.78 / info[2]
        if abs(delta) > 1e-6:
            votes[p["obj_id"]].append(math.log1p(delta))
    common = [float(np.median(x)) for x in votes.values()]
    photo = surface.estimate(common)[0] if common else 0.0
    strong = {
        r["obj_id"]
        for r in rows
        if r["score"] >= 0.16
        and r["obj_id"] in local
        and r["obj_id"] in trace["samples"]
    }
    trace["photo"] = photo
    trace["sources"] = len(strong)
    trace["votes"] = common
    changes = []
    for i, p in enumerate(rows):
        k = p["obj_id"]
        r = local_rows[i]
        ref = local.get(k, 0.0)
        ave = 0.5 * (visible.get(k, 0.0) + high.get(k, 0.0))
        # Reject a shared correction that contradicts direct registration at visible sites.
        credible = (
            len(strong) >= 3
            and photo * ave > 0
            and high.get(k, 0.0) * visible.get(k, 0.0) > 0
        )
        signed = np.sign(ave)
        if credible:
            calibrated = float(np.median([visible[k], high[k], 1.5 * photo]))
            # Errors from a limited field of view are shared, and do not shrink with extra pixels.
            magnitude = np.sqrt(0.5 * (visible[k] ** 2 + high[k] ** 2))
            target = signed * min(0.04, 0.70 * magnitude + 0.30 * abs(calibrated))
        else:
            target = ref
        independent = (
            len(strong) < 3
            and len(strong) > 0
            and len(votes) > 0
            and max([len(a) for a in votes.values()]) >= 2
        )
        if independent and photo * ref > 0:
            target = 0.60 * ref + 0.40 * float(np.clip(photo, -0.03, 0.03))
        ray = np.array(geom[i][:3])
        t = np.array(r["t"]) + (
            np.asarray(p["t"]) - np.asarray(r["t"]) + ray
        ) * math.expm1(target - ref)
        changes.append(dict(r, t=t.tolist()) if t[2] > 0 else r.copy())
    return changes
