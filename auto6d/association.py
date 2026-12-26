"""Associate instance masks in a calibrated rig before evaluating pose hypotheses.

All translations and CAD diameters are in mm. Centers estimate the location of
the *visible object*, not the transformed CAD origin. The pose solver must still
check the rendered CAD and handle symmetry. No reference mask is required.

The same geometric gates apply to each CAD independently. Normalized mask
span must be in (0.055, 1.43) and reprojection miss below 0.265 diameters.
The depth prior is a fallback for ill-conditioned rays and a soft constraint
otherwise. Occlusion can shift the observed centroid, and a narrow baseline
alone cannot discriminate repeated objects on the same epipolar line.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import linear_sum_assignment

from .schema import Detection, View


@dataclass(frozen=True)
class Group:
    """One hypothesis. Each index is (view number, original detection number).

    Prior is bounded ranking evidence, not a calibrated probability. Alternative
    groups can share observations. They are not independent instance counts.
    """

    oid: int
    indices: tuple[tuple[int, int], ...]
    prior: float
    center: np.ndarray | None = field(default=None, compare=False)


@dataclass
class _Mask:
    key: tuple[int, int]
    origin: np.ndarray
    axis: np.ndarray
    rays: np.ndarray
    span: float
    z: float
    weight: float
    confidence: float
    rect: tuple[int, int, int, int]
    bitmap: np.ndarray
    area: int


def _describe(
    view: View, det: Detection, key: tuple[int, int], diameter: float
) -> _Mask:
    # Work in CAD diameters internally so pixel resolution, baseline length and
    # the physical scale of the deployment do not need separate policies.
    T = np.asarray(view.view_to_ref, dtype=np.float64)
    inv_K = np.linalg.inv(np.asarray(view.K, dtype=np.float64))
    binary = np.asarray(det.mask)
    if binary.shape != view.rgb.shape[:2]:
        raise ValueError("Mask shape does not match its camera image")
    bitmap = (
        binary.view(np.uint8) if binary.dtype == bool else (binary != 0).view(np.uint8)
    )
    left, top, w, h = cv2.boundingRect(bitmap)
    if not w or not h:
        raise ValueError("Empty instance mask")
    roi = np.s_[top : top + h, left : left + w]
    mask = bitmap[roi]
    m = cv2.moments(mask, binaryImage=True)
    area = int(m["m00"])
    center = np.array([m["m10"], m["m01"]]) / area + [left, top]
    box = np.array([left + (w - 1) / 2, top + (h - 1) / 2])
    # An occluded crescent or a concave part can move its mask centroid
    # quite far from the box center. Test both, then merge equivalent tracks.
    uv = np.stack([0.7 * center + 0.3 * box, box])
    rays = np.column_stack([uv, np.ones(2)]) @ inv_K.T @ T[:3, :3].T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    hull = cv2.convexHull(cv2.findNonZero(mask)).reshape(-1, 2)
    span = float(pdist(hull @ inv_K[:2, :2].T).max()) if len(hull) > 1 else 0.0
    span += np.linalg.norm(inv_K[:2, :2], ord="fro") / np.sqrt(2)

    z = weight = 0.0
    if view.depth is not None:
        observed = view.depth[roi][mask != 0]
        observed = observed[(observed > 20) & np.isfinite(observed)]
        if len(observed) >= max(8, 0.01 * area):
            z = float(np.median(observed)) / diameter
            mad = np.median(np.abs(observed / diameter - z))
            weight = min(1.0, len(observed) / (0.25 * area)) / (1.0 + (mad / 0.24) ** 2)
    return _Mask(
        key,
        T[:3, 3] / diameter,
        T[:3, 2],
        rays,
        span,
        z,
        weight,
        float(np.clip(det.score, 0.0, 1.0)),
        (left, top, left + w, top + h),
        mask,
        area,
    )


def _duplicate(a: _Mask, b: _Mask) -> bool:
    # Deduplicate nearly identical segmentations from different producers.
    # A shared bounding box alone cannot identify thin interlocking parts.
    l, t, r, d = a.rect
    x, y, u, v = b.rect
    i, j, k, q = max(l, x), max(t, y), min(r, u), min(d, v)
    if (
        i >= k
        or j >= q
        or min(a.area, b.area, (k - i) * (q - j)) < 0.82 * max(a.area, b.area)
    ):
        return False
    intersection = np.count_nonzero(
        a.bitmap[j - t : q - t, i - l : k - l] & b.bitmap[j - y : q - y, i - x : k - x]
    )
    return intersection >= 0.82 * (a.area + b.area - intersection)


class _Geometry:
    """A single CAD's bearings. Index by detector row, never by class number."""

    def __init__(self, masks: list[_Mask], mode: int):
        self.masks = masks
        self.origin = np.stack([m.origin for m in masks])
        self.axis = np.stack([m.axis for m in masks])
        self.ray = np.stack([m.rays[mode] for m in masks])
        self.span = np.array([m.span for m in masks])
        self.z = np.array([m.z for m in masks])
        self.depth = np.array([m.weight for m in masks])
        self.score = np.array([m.confidence for m in masks])
        self.projector = np.eye(3) - self.ray[:, :, None] * self.ray[:, None, :]

    def evidence(self, p, ids):
        # Transverse distances are the epipolar gap for a pair and the
        # reprojection residual for a larger group. Use the optical Z for size.
        delta = p - self.origin[ids]
        ray = self.ray[ids]
        along = (delta * ray).sum(-1)
        gap = np.linalg.norm(delta - along[..., None] * ray, axis=-1)
        z = (delta * self.axis[ids]).sum(-1)
        span = self.span[ids] * z
        # A range pixel observes the front surface. Do not force the center
        # onto that surface or trust isolated background measurements.
        dz = z - self.z[ids]
        valid = (
            (p[..., 2] > 0)
            & (along > 0)
            & (z > 0)
            & (gap < 0.265)
            & (span > 0.055)
            & (span < 1.43)
            & ((self.depth[ids] < 0.6) | ((dz > -0.62) & (dz < 0.79)))
        )
        shape_error = np.log(np.maximum(span, 0.01) / 0.84)
        cost = (gap / 0.17) ** 2 + 0.28 * shape_error**2
        # Occlusion may shorten the mask but cannot make a correctly sized
        # CAD appear larger. Account for off-axis perspective before penalizing
        # aliases from aligning adjacent repeats at a spurious distance.
        perspective = np.maximum(1.0, along / np.maximum(z, 1.0e-6))
        cost += (np.maximum(0.0, span / perspective - 1.06) / 0.28) ** 2
        cost += self.depth[ids] * ((dz - 0.13) / 0.45) ** 2
        return np.where(valid, (0.28 + 0.72 * self.score[ids]) / (1 + cost), 0.0)

    def fit(self, indices):
        ids = np.asarray(indices)
        origins = self.origin[ids]
        P = self.projector[ids]
        H = P.sum(axis=0)
        b = (P @ origins[..., None]).sum(axis=0)[:, 0]
        parallax = np.linalg.eigvalsh(H)[0] / len(ids)
        if np.max(np.linalg.norm(origins - origins[0], axis=1)) < 1e-5:
            parallax = 0.0
        has_range = self.depth[ids].max() >= 0.35
        if parallax < 1e-5 and not has_range:
            return None
        if parallax < 2.5e-4 and has_range:
            # Only range measurements can resolve translation along parallel
            # rays. Regularize optical Z, not Euclidean range.
            w = self.depth[ids]
            A = self.axis[ids]
            z = self.z[ids] + 0.13 + (A * origins).sum(1)
            H += (A.T * w) @ A
            b += A.T @ (w * z)
        p = np.linalg.solve(H, b)
        if not np.isfinite(p).all() or p[2] <= 0:
            return None
        q = self.evidence(p, ids)
        if q.min() <= 0:
            return None
        return p, float((0.75 * q.mean() + 0.25 * q.min()) * (1.0 - 0.26 / len(ids)))

    def seeds(self, left, right):
        # Closest points of two positive camera rays. For nearly parallel rays
        # the depth-supported point replaces triangulation, never an epsilon
        # denominator or an invented stereo baseline.
        a, b = left[:, None], right[None, :]
        u, v = self.ray[a], self.ray[b]
        diff = self.origin[b] - self.origin[a]
        cosine = (u * v).sum(-1)
        det = np.maximum(0.0, 1.0 - cosine**2)
        has_range = np.maximum(self.depth[a], self.depth[b]) >= 0.35
        weak = (
            (det < 4e-5)
            | (np.linalg.norm(diff, axis=-1) < 1e-5)
            | (has_range & (det < 1e-3))
        )
        ta = ((diff * u).sum(-1) - cosine * (diff * v).sum(-1)) / np.where(
            weak, 1.0, det
        )
        tb = cosine * ta - (diff * v).sum(-1)
        p = (
            self.origin[a] + ta[..., None] * u + self.origin[b] + tb[..., None] * v
        ) / 2
        if weak.any():
            ids = np.where(self.depth[a] > self.depth[b], a, b)
            scale = (self.z[ids] + 0.13) / (self.ray[ids] * self.axis[ids]).sum(-1)
            anchor = self.origin[ids] + scale[..., None] * self.ray[ids]
            p = np.where(weak[..., None], anchor, p)
        score = np.sqrt(self.evidence(p, a) * self.evidence(p, b))
        score[weak & ~has_range] = 0.0
        # Reserve alternatives per observation on *both* cameras before global
        # selection. A high-score repeated part must not displace a rarer site.
        selected = np.zeros_like(score, dtype=bool)
        for s, marked in ((score, selected), (score.T, selected.T)):
            best = np.argsort(-s, axis=1, kind="stable")[:, :2]
            np.put_along_axis(marked, best, True, axis=1)
        i, j = np.nonzero(selected & (score > 0))
        return left[i], right[j], p[i, j]


def _grow(geom, by_camera):
    """Expand each seed, then check all camera rays in the same reference frame."""
    seen = set()
    for a, b in combinations(by_camera, 2):
        left, right, centers = geom.seeds(by_camera[a], by_camera[b])
        if not len(left):
            continue
        tracks = [[int(i), int(j)] for i, j in zip(left, right)]
        for cam, rows in by_camera.items():
            if cam in (a, b):
                continue
            evidence = geom.evidence(centers[:, None], rows[None, :])
            for k, idx in enumerate(evidence.argmax(1)):
                if evidence[k, idx] > 0.23:
                    tracks[k].append(int(rows[idx]))
        for i, j, track in zip(left, right, tracks):
            # A poor third camera cannot invalidate an independent stereo pair.
            for ids in (tuple(sorted(track)), tuple(sorted([int(i), int(j)]))):
                if ids not in seen:
                    seen.add(ids)
                    fitted = geom.fit(ids)
                    if fitted is not None:
                        yield ids, *fitted


def _automatic(oid, masks, diameter):
    by_camera = defaultdict(list)
    unique = []
    for m in sorted(masks, key=lambda m: (-m.confidence, m.key)):
        camera = m.key[0]
        if not any(_duplicate(m, unique[i]) for i in by_camera[camera]):
            by_camera[camera].append(len(unique))
            unique.append(m)
    if len(by_camera) < 2:
        return []
    cameras = {i: np.asarray(rows) for i, rows in sorted(by_camera.items())}
    candidates = {}
    for mode in (0, 1):
        geom = _Geometry(unique, mode)
        for ids, center, quality in _grow(geom, cameras):
            if ids not in candidates or quality > candidates[ids][1]:
                candidates[ids] = (center, quality)
    assigned = set()
    if len(cameras) == 2 and candidates:
        # Resolve same-CAD stereo competition jointly. Greedy nearest-neighbor
        # matching can spend the only feasible partner of a second instance.
        left, right = cameras.values()
        ii, jj = {k: i for i, k in enumerate(left)}, {k: j for j, k in enumerate(right)}
        scores = np.zeros((len(left), len(right)))
        for ids, (_, q) in candidates.items():
            a, b = sorted(ids, key=lambda k: unique[k].key)
            scores[ii[a], jj[b]] = q
        x, y = linear_sum_assignment(scores, maximize=True)
        assigned = {
            tuple(sorted([int(left[i]), int(right[j])]))
            for i, j in zip(x, y)
            if scores[i, j] > 0
        }

    def order(ids):
        q = candidates[ids][1]
        # A third camera can disambiguate stereo. Do not keep increasing
        # this bonus if a repeated pattern attracts yet more spurious links.
        return (ids in assigned, q * (1.11 if len(ids) > 2 else 1.0))

    main, alternative = [], []
    used = {}
    for ids in sorted(candidates, key=order, reverse=True):
        center, q = candidates[ids]
        links = tuple(sorted(unique[i].key for i in ids))
        shared = [used[i] for i in ids if i in used]
        if len(shared) == len(ids):
            # The entire set is already explained or would splice instances.
            continue
        if not shared:
            for i in ids:
                used[i] = len(main)
            main.append(Group(oid, links, q, center * diameter))
        elif len(set(shared)) == 1 and q >= 0.68 * main[shared[0]].prior:
            # Keep an unused competing observation only if it explains a
            # genuinely different spatial hypothesis.
            if (
                np.linalg.norm(center * diameter - main[shared[0]].center)
                > 0.15 * diameter
            ):
                alternative.append(Group(oid, links, q * 0.55, center * diameter))
    # Avoid Cartesian-product growth in ambiguous rows. Retain no more than
    # one additional hypothesis per peak camera occupancy for this CAD.
    return main + alternative[: max(map(len, cameras.values()))]


def associate(views: list[View], diameters: dict[int, float]) -> list[Group]:
    """Find calibrated multi-camera hypotheses. Leave singletons to the caller.

    Explicit instance labels are authoritative and must be unique per camera,
    refer to one CAD, and agree geometrically. Untagged observations are never
    merged into named tracks. Ambiguous stereo can return lower-priority
    alternatives sharing masks; final pose validation and NMS are still needed.
    """
    if not 1 <= len(views) <= 8:
        raise ValueError("Expected one to eight cameras")
    if len(views) == 1 and all(r.instance is None for r in views[0].detections):
        return []
    tagged = defaultdict(list)
    automatic = defaultdict(list)
    for i, view in enumerate(views):
        for j, det in enumerate(view.detections):
            d = diameters.get(det.oid)
            if d is None or not np.isfinite(d) or d <= 0:
                raise ValueError("Expected a positive CAD diameter for each detection")
            m = _describe(view, det, (i, j), d)
            if det.instance is None:
                automatic[det.oid].append(m)
            else:
                group = tagged[det.instance]
                if group and (group[0][0] != det.oid or group[-1][1].key[0] == i):
                    raise ValueError(
                        "Conflicting CAD or duplicate camera for one instance"
                    )
                group.append((det.oid, m))
    fixed = []
    for track in tagged.values():
        if len(track) < 2:
            continue
        oid = track[0][0]
        masks = [m for _, m in track]
        fits = [_Geometry(masks, mode).fit(range(len(masks))) for mode in (0, 1)]
        best = max((f for f in fits if f is not None), key=lambda f: f[1], default=None)
        if best is None:
            raise ValueError(
                "Explicit instance is geometrically inconsistent or has no parallax or depth"
            )
        center, prior = best
        fixed.append(
            Group(oid, tuple(m.key for m in masks), prior, center * diameters[oid])
        )
    result = [
        g
        for oid, masks in automatic.items()
        for g in _automatic(oid, masks, diameters[oid])
    ]
    return fixed + sorted(result, key=lambda g: (-g.prior, g.indices))
