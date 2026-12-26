"""Look again at image regions with poor 3D support. All decisions are frame-local."""

import numpy as np
import cv2
from pycocotools import mask as coco
from . import mask_selection as masks, observation_data as adapter, pose_modes as modes
from .surface_roles import _local
from .crop_size import DEFAULT_CROP_SIZE
from .prepare_bop import crop_transform

LIMIT = 8


def bitmap(g):
    c = g["seg"]["counts"]
    return (
        np.repeat((np.arange(len(c)) % 2).astype("u1"), c)
        .reshape(g["seg"]["size"], order="F")
        .copy()
    )


def pick(raw, previous, sources):
    """Use the untruncated detections. Bound the number of masks that need depth reads."""
    clean = [g for g in raw if g["src"] in sources]
    if not clean:
        return []
    n = len(clean)
    allrows = clean + previous
    size = clean[0]["seg"]["size"]
    rle = coco.frPyObjects([g["seg"] for g in allrows], *size)
    iou = coco.iou(rle[:n], rle, [0] * len(rle))
    obj = np.array([g["oid"] for g in allrows])
    same = iou * (obj[:n, None] == obj[None, :])
    name = np.array([g["src"] for g in clean])
    val = np.array([g["score"] for g in clean])
    area = np.array([sum(g["seg"]["counts"][1::2]) for g in clean])
    norm = np.zeros(n)
    site = np.zeros(n)
    agree = np.zeros(n)
    for src in sources:
        keep = name == src
        if not keep.any():
            continue
        norm[keep] = masks._normalize(val[keep])
        site += iou[:, :n][:, keep].max(1) / len(sources)
        agree += same[:, :n][:, keep].max(1) / len(sources)
    busy = same[:, n:].max(1, initial=0.0)
    quality = (0.22 + 0.78 * norm) * (0.35 + 0.65 * agree) * (0.5 + 0.5 * site)
    # Treat a class disagreement on a repeatedly observed site as a reason
    # for another check. Keep a smaller alternative if its context is different.
    ambiguity = (iou[:, :n] - same[:, :n]).max(1, initial=0.0)
    priority = (
        quality**0.5
        * (0.35 + 0.65 * site)
        * (1.0 - 0.45 * busy)
        * (0.75 + 0.25 * ambiguity)
    )
    valid = (area >= 48) & (area < 0.65 * np.prod(size))
    out = []
    for j in np.argsort(-priority, kind="stable"):
        if not valid[j]:
            continue
        out.append(
            dict(
                clean[j],
                unified_prior=float(quality[j]),
                novelty=float(1.0 - busy[j]),
                priority=float(priority[j]),
            )
        )
        valid &= same[:, j] < 0.72
        if len(out) == 48:
            break
    return out


def locate(rows, poses, info, z, K):
    """Use depth only for scale and exclusion of already localized surfaces, in mm."""
    if not rows:
        return []
    xy = []
    for p in poses:
        if p["score"] < 0.04:
            continue
        m = info[str(p["obj_id"])]
        c = np.array(
            [m.get("min_" + a, 0) + 0.5 * m.get("size_" + a, 0) for a in "xyz"]
        )
        center = np.array(p["R"]).reshape(3, 3) @ c + np.array(p["t"])
        xy.append((p["obj_id"], center, p["score"]))
    usable = []
    for j, g in enumerate(rows):
        area = bitmap(g)
        x, y, w, h = cv2.boundingRect(area)
        depth = z[y : y + h, x : x + w]
        valid = (area[y : y + h, x : x + w] > 0) & (depth > 0) & (depth < 65535)
        sample = depth[valid]
        if len(sample) < 24:
            continue
        d = float(info[str(g["oid"])]["diameter"])
        d0 = float(np.median(sample))
        span = max(w, h)
        pixels = 0.5 * (K[0, 0] + K[1, 1]) * d / max(d0, 1.0)
        fraction = span / max(pixels, 1.0)
        if not 0.085 < fraction < 1.38:
            continue
        center = (
            np.linalg.solve(K, np.array([x + 0.5 * (w - 1), y + 0.5 * (h - 1), 1.0]))
            * d0
        )
        q = 0.0
        for oid, p, s in xy:
            if oid != g["oid"]:
                continue
            delta = (center - p) / d
            q = max(
                q,
                s
                / (
                    1.0
                    + (delta[0] ** 2 + delta[1] ** 2) / 0.22**2
                    + ((delta[2] + 0.23) / 0.38) ** 2
                ),
            )
        # Estimate the physical extent of a truncated silhouette. Keep the
        # original ray bundle and pixel centres, increasing context only.
        pad = float(np.clip(1.07 / max(fraction, 0.05), 1.50, 2.30))
        coherence = float(np.mean(np.abs(sample - d0) < 0.40 * d))
        score = (
            g["priority"]
            * (0.8 + 0.2 * coherence)
            * (0.45 + 0.55 * min(1.0, fraction / 0.35))
            / (1.0 + 4.0 * q)
        )
        usable.append((score, j, pad, q))
    usable.sort(reverse=True)
    chosen = []
    for score, j, pad, q in usable[:LIMIT]:
        g = rows[j]
        chosen.append(
            dict(
                g,
                id=len(chosen),
                cluster=len(chosen),
                pad=pad,
                unified_prior=float(np.clip(0.22 + 0.78 * g["unified_prior"], 0, 1)),
            )
        )
    return chosen


def request(g, rgb, depth, K, cad, dev, *, crop_size=DEFAULT_CROP_SIZE):
    def roi(mask, side, _pad):
        return crop_transform(mask, side, g["pad"])

    return _local(adapter.request, crop_transform=roi)(
        rgb, bitmap(g), depth * 0.001, K, cad, dev, True, crop_size=crop_size
    )


def solve(rows, pred, db, key, dev, base):
    if not rows:
        return base, dict(requests=0)
    return modes.apply(db, key, rows, pred, dev, base)
