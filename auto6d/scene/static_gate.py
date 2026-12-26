"""Detect physically distinct consensus clusters without viewing scene labels."""

import numpy as np


def check_motion(frames, R, t, edges):
    # A shifted pile of identical parts may form a locally excellent but
    # contradictory secondary camera solution. Test the actual matched centres,
    # not the reference-frame origin (which can be many diameters away).
    src = np.array([e.i for _, e in edges])
    dst = np.array([e.j for _, e in edges])
    centers = np.array([frames[e.i].p[e.ids[:, 0]].mean(0) for _, e in edges])
    diam = np.array([frames[e.i].d[e.ids[:, 0]].mean() for _, e in edges])
    local_R = np.stack([e.R for _, e in edges])
    local_t = np.stack([e.t for _, e in edges])
    model_R = R[dst] @ R[src].transpose(0, 2, 1)
    diff = model_R - local_R
    offset = t[dst] - np.einsum("nij,nj->ni", model_R, t[src]) - local_t
    shift = (
        np.linalg.norm(np.einsum("nij,nj->ni", diff, centers) + offset, axis=1) / diam
    )
    angle = np.linalg.norm(diff, axis=(1, 2))
    conflict = (shift > 0.155) | (angle > 0.27)
    weak = (shift > 0.09) | (angle > 0.18)

    def amount(criterion):
        return np.bincount(np.r_[src[criterion], dst[criterion]], minlength=len(frames))

    links = amount(slice(None))
    opposite = amount(conflict)
    uncertain = amount(weak)
    drop = ((opposite >= 2) & (opposite > 0.22 * links)) | (
        (uncertain >= 3) & (uncertain > 0.62 * links)
    )
    ok = (~conflict) & ~drop[src] & ~drop[dst]
    return [e for e, k in zip(edges, ok) if k]
