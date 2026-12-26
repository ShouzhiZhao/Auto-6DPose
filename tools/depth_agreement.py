"""Conservative agreement between the original score and depth-based assignment."""

import math


def soften(original, owned):
    if len(original) != len(owned):
        raise ValueError("Assignment may not change count")
    result = []
    for a, b in zip(original, owned):
        if any(a[k] != b[k] for k in ("scene_id", "im_id", "obj_id", "R", "t")):
            raise ValueError("Geometric candidate changed")
        if not 0 <= b["score"] <= a["score"] <= 1:
            raise ValueError("Unexpected confidence")
        v = (
            math.sqrt(a["score"] * b["score"])
            if a["score"] != b["score"]
            else a["score"]
        )
        result.append(dict(a, score=v))
    return result
