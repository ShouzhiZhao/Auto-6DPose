"""Convert ordered groups of RGB masks into the inputs for one pose solver."""

from dataclasses import replace

from tools import mask_selection
from tools.inference_pipeline import _rle
from tools.surface_roles import _local


def prompts(view):
    """Preserve the first input stream and select corroborated masks from all streams.

    Stream order follows the observation. Custom source names have the same role
    as any other name in that position. Supplied instance IDs bypass clustering.
    """
    detections = view.detections
    groups = {}
    for i, det in enumerate(detections):
        if det.instance is not None:
            return list(detections)
        groups.setdefault(det.source, []).append(i)
    if len(groups) <= 1:
        return list(detections)

    initial = []
    rows = []
    for name, indices in groups.items():
        ranked = sorted(indices, key=lambda i: -detections[i].score)
        limit = len(ranked) if not initial else mask_selection.SOURCE_LIMIT
        candidates = [
            dict(
                index=i,
                oid=detections[i].oid,
                score=detections[i].score,
                src=name,
                seg=_rle(detections[i].mask),
            )
            for i in ranked[:limit]
        ]
        if not initial:
            initial = candidates
        rows.extend(candidates[: mask_selection.SOURCE_LIMIT])

    propose = _local(mask_selection._proposals, NAMES=tuple(groups))
    selected = mask_selection._select(propose(rows))
    unique = {(p["src"], p["oid"], tuple(p["seg"]["counts"])): p for p in initial + selected}
    return [
        replace(detections[p["index"]], score=float(p.get("prior", p["score"]))) for p in unique.values()
    ]
