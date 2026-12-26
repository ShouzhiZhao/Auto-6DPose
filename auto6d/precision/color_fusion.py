"""Frame-local mask ownership and competing pose scores for RGB scene fusion."""

import numpy as np

from ..scene.transfer import points


class FrameAssets:
    """Limit image and proposal storage to a single calibrated block."""

    def __init__(self, models, load_view):
        self.models = models
        self.load_view = load_view
        self.views = {}

    def image(self, key):
        view = self.views[key]
        return view.K, view.rgb

    def masks(self, key, step):
        unique = {}
        masks = []
        labels = []
        for d in self.views[key].detections:
            fingerprint = d.mask.tobytes()
            if fingerprint not in unique:
                unique[fingerprint] = len(masks)
                masks.append(d.mask[::step, ::step])
            labels.append((unique[fingerprint], d.oid, d.score))
        return np.asarray(masks, np.uint8), labels


def compete(rows, models):
    # Use the symmetry-compatible center from the CAD metadata.
    if not rows:
        return []
    order = sorted(rows, key=lambda q: -q[1])
    o, p, _, C = points(order, models)
    diam = np.asarray([models[k].d for k in o])
    pos = C[:, :2] / C[:, 2:]
    z = C[:, 2]
    lateral = (
        np.linalg.norm(pos[:, None] - pos[None], axis=-1) * np.sqrt(z[:, None] * z[None]) / diam[:, None]
    )
    axial = abs(z[:, None] - z[None]) / diam[:, None]
    energy = (lateral / 0.115) ** 2 + (axial / 0.203) ** 2
    candidate = np.tril((o[:, None] == o[None]) & (energy < 3.4) & (p[None] > 0.009), -1)
    if not candidate.any():
        return order
    overlap = np.exp(-0.75 * energy) * candidate
    strength = np.minimum(p / (p + 0.055) * 1.27, 1.0)
    for i in np.flatnonzero(candidate.any(1)):
        weight = np.exp(-3.75 * np.max(overlap[i] * strength))
        p[i] *= weight
        strength[i] *= weight
    return sorted([(r[0], float(p[i]), r[2], r[3]) for i, r in enumerate(order)], key=lambda q: -q[1])
