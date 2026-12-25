"""Per-frame compute allocation using only calibrated detections and the supplied assets."""

from collections import defaultdict
import numpy as np
from . import v11lm_consensus as consensus, v11lm_residual as rescue

BUDGET = 128


# A complete object-pose call costs three image encodings. Count independent
# original views as one. When the extras exceed the budget reuse the primary
# packet, rather than restricting individual categories by their identity.
def structure(poses, info):
    occupied = defaultdict(list)
    for p in sorted(poses, key=lambda g: -float(g["score"])):
        if p["score"] < 0.25:
            continue
        label = p["obj_id"]
        model = info[str(label)]
        c = np.asarray(
            [
                model.get("min_" + axis, 0.0) + 0.5 * model.get("size_" + axis, 0.0)
                for axis in "xyz"
            ]
        )
        center = np.asarray(p["R"]).reshape(3, 3) @ c + np.asarray(p["t"])
        if all(
            np.linalg.norm(center - x) >= 0.33 * model["diameter"]
            for x in occupied[label]
        ):
            occupied[label].append(center)
    return len(occupied), max(map(len, occupied.values()), default=0)


def allocate(poses, info, textured, cost):
    n, repeats = structure(poses, info)
    if not textured:
        return "focus"
    if repeats >= 3:
        return "cluster"
    if n < 3 or cost > BUDGET:
        return "peaks"
    return "recover"


def choose(poses, rows, raw, info, meshes):
    sources = (
        rescue.SEVEN if {g["src"] for g in raw} == set(rescue.SEVEN) else rescue.FIVE
    )
    use = [g for g in raw if g["src"] in sources]
    models = sorted(set([r["oid"] for r in use]) | set(int(k) for k in info))
    # The published result only needs counts, never detector confidences
    # accumulated across images. The full catalog is provided via info.
    offered = rescue.offers(use, rows, poses, models, sources)
    number = len(consensus.select(use, sources)) + 3 * len(offered)
    textured = any(
        getattr(m.visual, "kind", None) in ("vertex", "texture")
        for m in meshes.values()
    )
    stack = allocate(poses, info, textured, number)
    return dict(stack=stack, ownership=False, orphans=False, flip="off")
