"""Estimate camera poses from independent object landmarks in a static scene."""

import numpy as np
from . import anchors, edges, adjust


def estimate(results, models):
    # Compact user IDs before pairwise histograms. Only detections, never GT, enter the solver.
    index = {o: i for i, o in enumerate(models)}
    cad = {}
    for o, (mesh, info) in models.items():
        meta = dict(info)
        for axis, minimum, size in zip("xyz", mesh.bounds[0], mesh.extents):
            meta["min_" + axis] = minimum
            meta["size_" + axis] = size
        cad[index[o]] = anchors.shape(meta)
    frames = []
    for i, res in enumerate(results):
        rows = []
        for p in res["poses"]:
            q = p["score"]
            rows.append(
                [
                    0,
                    i,
                    index[p["obj_id"]],
                    (q / (q + 0.30)) ** 0.86,
                    *p["R"],
                    *p["t"],
                    0,
                ]
            )
        if rows:
            f = anchors.frame(i, np.array(rows, float), cad)
            if f.n >= 2 and f.high.any():
                frames.append(f)
    pairs = []
    for i, a in enumerate(frames):
        for j in range(i + 1, min(i + 51, len(frames))):
            e = edges.register(i, j, a, frames[j], cad)
            if e is not None:
                pairs.append(e)
    if not pairs:
        return []
    components = []
    for block in adjust.solve(0, frames, pairs, cad):
        cams = {}
        for node in block["frames"]:
            m = np.eye(4)
            m[:3, :3] = node["Rcw"]
            m[:3, 3] = node["tcw"]
            cams[node["im"]] = m
            results[node["im"]]["reliability"] = node["reliability"]
        # Transform each camera to this connected component's first view.
        ref = cams[min(cams)]
        components.append({i: ref @ np.linalg.inv(m) for i, m in sorted(cams.items())})
    return components
