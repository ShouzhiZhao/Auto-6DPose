"""Review a weak CAD claim using mask shape, color and the estimated camera range."""

from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from pycocotools import mask as coco

from tools.inference_pipeline import _rle
from ..scene.identity import descriptor, directions, palette, samples, twist


def ten(x):
    return torch.as_tensor(np.array(x, copy=True), device="cuda", dtype=torch.float32)


def _templates(model, rotations, twists):
    """Keep only silhouette channels and the scale for each synthetic orientation."""
    mesh, info = model
    xyz = ten(mesh.vertices)
    tri = torch.tensor(np.array(mesh.faces), device="cuda", dtype=torch.int32)
    center = 0.5 * (xyz.amin(0) + xyz.amax(0))
    chunk = min(192, max(3, 2800000 // max(len(xyz), len(tri))))
    points = torch.cat([samples(xyz, tri, center, info["diameter"], r) for r in rotations.split(chunk)])
    masks = []
    scales = []
    for q in twists.split(5):
        p = (points[:, None] @ q[None].mT).flatten(0, 1)
        feat, _, scale, _ = descriptor(p, torch.ones_like(p[:, :, 0]))
        masks.append(feat.view(len(rotations), -1, feat.shape[-1])[..., :225].half())
        scales.append(scale.view(len(rotations), -1))
    return center, torch.cat(masks, 1), torch.cat(scales, 1)


def setup(models):
    names = np.asarray(sorted(models))
    rotations = directions(224, "cuda")
    twists = twist(24, "cuda")
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        data = [_templates(models[o], rotations, twists) for o in names]
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)
    centers, masks, scales = zip(*data)
    features = torch.stack(masks).flatten(0, 2).float()
    colors = [palette(models[o][0]) for o in names]
    return SimpleNamespace(
        names=names,
        lookup={o: i for i, o in enumerate(names)},
        pivots=torch.stack(centers).cpu().numpy(),
        scale=torch.stack(scales),
        appearance=F.normalize(features, dim=1).half(),
        colors=np.stack([v if v is not None else np.full(3, np.nan) for v in colors]),
    )


def sample_color(obs, shape, K, rgb, size=576):
    selection = []
    points = []
    areas = []
    colors = []
    for i, r in enumerate(obs):
        raw = r["segmentation"]
        runs = np.asarray(raw["counts"], np.int64)
        lengths = runs[1::2]
        end = np.cumsum(lengths)
        a = end[-1]
        if a < 100:
            continue
        locate = ((np.arange(size) + 0.5) * a / size).astype(int)
        idx = np.searchsorted(end, locate, side="right")
        starts = np.cumsum(runs)[::2][: len(end)]
        flat = locate + starts[idx] + lengths[idx] - end[idx]
        y, x = flat % shape[0], flat // shape[0]
        pixels = rgb[y, x].astype(float)
        bright = pixels.mean(1)
        colors.append(np.median((pixels + 25) / (bright[:, None] + 25), axis=0))
        uv = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.zeros(size)], 1)
        selection.append(i)
        areas.append(a)
        points.append(uv * 1000)
    if not selection:
        return None
    return np.array(selection), ten(points), np.array(areas), np.asarray(colors)


def collect(view, bank, poses):
    K, rgb = view.K, view.rgb
    det = [dict(category_id=r.oid, segmentation=_rle(r.mask), score=r.score) for r in view.detections]
    samples = sample_color(det, rgb.shape[:2], K, rgb)
    if samples is None:
        return []
    loc = np.zeros(len(det))
    alt = []
    for p in poses:
        ((cam, j),) = p["evidence"]["indices"]
        assert cam == 0 and p["obj_id"] == det[j]["category_id"] and p["evidence"]["depth_views"] == 0
        q = float(p["score"])
        loc[j] = max(loc[j], q)
        if q > 0.11:
            k = bank.lookup[p["obj_id"]]
            center = np.asarray(p["R"], dtype=float).reshape(3, 3) @ bank.pivots[k] + p["t"]
            alt.append((q, center[2]))
    if not alt:
        return []
    distances = [z for q, z in sorted(alt, reverse=True)[:14]]
    zref = np.median(distances)
    ids, points, areas, colors = samples
    oid = np.array([det[j]["category_id"] for j in ids])
    strength = np.array([det[j]["score"] for j in ids])
    # Do not reassign a site that already has a reliable pose in the current frame.
    masks = [coco.frPyObjects(det[j]["segmentation"], *rgb.shape[:2]) for j in ids]
    iou = coco.iou(masks, masks, [0] * len(masks))
    maxscore = np.maximum.reduce((iou**2) * loc[ids][None, :], axis=1)
    good = (maxscore < 0.20) & (strength > 0.26)
    ix = np.flatnonzero(good)
    if len(ix) == 0:
        return []
    points = points[ix]
    feat, _, span, _ = descriptor(points, torch.ones_like(points[..., 0]))
    # The 2D shape channels cover the entire projected silhouette, measured
    # with cad model scale and the predicted ranges of other observed parts.
    corr = (feat[:, :225].half() @ bank.appearance.T).float()
    corr = corr.reshape(len(ix), len(bank.lookup), *bank.scale.shape[1:])
    ratio = span[:, None, None, None] * (float(zref) / 1000) / bank.scale[None]
    residual = torch.log(ratio)
    outside = (residual > 0.35) | (residual < -0.91)
    score = corr - 0.29 * residual.abs() ** 1.3 - outside * 0.21
    top, _ = score.flatten(2).max(2)
    top = top.cpu().numpy()
    same = oid[ix, None] == bank.names[None]
    chroma = np.linalg.norm(colors[ix, None] - bank.colors[None], axis=2)
    top -= np.nan_to_num(0.40 * chroma, nan=0.0).clip(0, 0.34)
    native = np.max(np.where(same, top, -4.0), 1)
    duplicate = (iou[ix] > 0.62).astype(float) @ (oid[:, None] == bank.names[None]).astype(float)
    top[duplicate > 0] = -4
    quality = top.max(1)
    gain = quality - native
    novel = np.clip(gain, -0.30, 0.18)
    q = (
        quality
        + 0.20 * (strength[ix] - 0.44)
        + 0.23 * novel
        - 0.42 * maxscore[ix]
        - 0.075 * np.clip((420 - areas[ix]) / 350, 0, 1)
    )
    priority = np.argsort(-q, kind="stable")
    picks = []
    for a in priority[:8]:
        if q[a] < 0.88 or quality[a] < 0.83:
            continue
        if len(picks) > 0 and q[a] < 0.968:
            continue
        k = int(np.argmax(top[a]))
        j = int(ids[ix[a]])
        if any(iou[ix[a], other["position"]] > 0.38 for other in picks):
            continue
        picks.append(
            dict(
                mask=j,
                position=int(ix[a]),
                o=int(bank.names[k]),
                prior=float(strength[ix[a]]),
                quality=float(quality[a]),
                source=int(oid[ix[a]]),
                native=float(maxscore[ix[a]]),
                rank=float(q[a]),
                gain=float(novel[a]),
                zref=float(zref),
            )
        )
        if len(picks) >= 2:
            break
    return picks


def plan(proposals):
    # Prefer a previously unexplained and still plausible foreground silhouette.
    def utility(r):
        return r["rank"] + 0.31 * (r["prior"] - 0.4) + 0.045 * min(1, r["native"] / 0.034)

    priority = sorted(proposals, key=utility, reverse=True)
    if not priority:
        return []
    top = priority[0]
    return [top] if utility(top) > 0.947 and top["prior"] > 0.316 else []
