"""Single-instance RGB refinement, with no catalogue or other-frame statistics.

The CAD and all translations have the same units (mm). The z-buffer used here
is synthetic. Pose updates pivot about a physical point on the supplied model,
not about the potentially offset origin in its mesh file.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from pose6d import rendering as rasterizer
from tools.crop_rendering import render_crops

from .edges import _rim
from .schema import Detection, View

SIDE = 160


def _crop(view, center, diameter):
    """Resample the observation and the intrinsics onto the same pixel lattice."""
    k = np.asarray(view.K, dtype=np.float64)
    uv = k @ center / center[2]
    step = max(k[0, 0], k[1, 1]) * 1.45 * diameter / center[2] / SIDE
    origin = uv[:2] - step * ((SIDE - 1) / 2)
    kc = k.copy()
    kc[:2, 2] -= origin
    kc[:2] /= step
    return kc, origin, step


def _observe(view, mask, origin, step, device):
    # Copy only the local image region, even when the original image is 4K.
    A = np.column_stack((np.eye(2) * step, origin)).astype("f")

    def sample(x, interpolation):
        return cv2.warpAffine(
            x, A, (SIDE, SIDE), flags=cv2.WARP_INVERSE_MAP | interpolation
        )

    rgb = sample(view.rgb, cv2.INTER_LINEAR)
    seg = sample(
        (
            mask.view(np.uint8)
            if mask.dtype == np.bool_
            else mask.astype(np.uint8, copy=False)
        ),
        cv2.INTER_NEAREST,
    )
    h, w = mask.shape
    x, y = origin[:, None] + step * np.arange(SIDE)
    valid = ((x >= 1) & (x < w - 2))[None] & ((y >= 1) & (y < h - 2))[:, None]
    pixels = torch.as_tensor(rgb, device=device).permute(2, 0, 1).float() / 255.0
    return torch.cat(
        (pixels, pixels.new_tensor(seg)[None], pixels.new_tensor(valid)[None])
    )


def _depth(vertices, faces, rotation, translation, k):
    uv = rasterizer.project(vertices, rotation[None], translation[None], k[None])
    return rasterizer.raster(uv, faces, SIDE)[0][0]


def _dice(z, scene):
    fg = (z > 0) * scene[4]
    m = scene[3] * scene[4]
    return 2 * (m * fg).sum() / (m.sum() + fg.sum()).clamp_min(1)


def _edges(z, scene):
    """Find visible, outward-facing CAD edges supported by color transitions."""
    xy, normals, depth, valid = _rim(z[None], size=768)
    points, normal, depth = xy[0], normals[0], depth[0]
    radial = points - (SIDE - 1) * 0.5
    lever = (radial * normal).sum(1)
    angle = torch.atan2(radial[:, 1], radial[:, 0]) / (2 * torch.pi) + 0.5
    radial_bins = (angle * 72).long() % 72
    radii = radial.norm(dim=1)
    outer = z.new_zeros(72).scatter_reduce_(0, radial_bins, radii * valid[0], "amax")
    keep = (
        valid[0]
        & (radii >= 0.86 * outer[radial_bins])
        & (lever > 12)
        & (lever > 0.35 * radii)
    )
    points, normal, depth, lever, angle = [
        a[keep] for a in (points, normal, depth, lever, angle)
    ]
    if len(depth) < 48:
        return None
    # Measured positions come from RGB. A mask alone cannot create an edge.
    offsets = torch.arange(-13, 14, device=z.device, dtype=z.dtype)
    grid = points[:, None, :] + offsets[:, None] * normal[:, None, :]
    lines = F.grid_sample(
        scene[None], (grid[None] + 0.5) * (2 / SIDE) - 1, align_corners=False
    )[0]
    contrast = (lines[:3, :, 5:-3] - lines[:3, :, 3:-5]).norm(dim=0) / np.sqrt(3.0)
    inside = lines[3, :, :-8] * (1 - lines[3, :, 8:])
    actual = (lines[4, :, :-8] > 0.99) & (lines[4, :, 8:] > 0.99)
    steps = offsets[4:-4]
    signal = (contrast - 0.025).clamp(0, 0.24) * inside * actual
    quality = signal / (1 + (steps / 8).square())
    peak, first = quality.max(1, keepdim=True)
    local = (steps - steps[first]).abs() <= 2
    runner = quality.masked_fill(local, 0).amax(1, keepdim=True)
    weight = (peak - runner).clamp_min(0).flatten()
    support = (contrast - 0.025).clamp_min(0) * inside * actual * local
    center = (support * steps).sum(1) / support.sum(1).clamp_min(1.0e-6)
    return normal, lever, depth, angle, center, weight


def _translation(z, scene, center, K, diameter):
    """Fit a shared scale and a nuisance lateral shift on complementary arcs.

    For a contour point at z_i, translation along the center ray by fraction s
    moves the image point toward the projected center, by s*C_z/(z_i+s*C_z).
    Fitting x and y offsets as well prevents lateral bias from becoming scale.
    """
    evidence = _edges(z, scene)
    if evidence is None:
        return None
    n, lever, depth, angle, target, w = evidence
    ok = w > 0.025
    bucket = (angle * 12).long() % 12
    mass = (w[:, None] * (bucket[:, None] == torch.arange(12, device=z.device))).sum(0)
    direction = n[ok] @ z.new_tensor([[1, 0], [0, 1], [-1, 0], [0, -1]]).T
    visible = (direction > 0.55).sum(0) >= 5
    if not bool(
        (ok.sum() >= 36)
        & ((mass > 0.28).sum() >= 5)
        & (visible[:2] & visible[2:]).any()
    ):
        return None
    fold = (angle * 32).long() % 2
    w = w / mass[bucket].clamp_min(1.0)
    w = torch.stack([w * (fold == 0), w * (fold == 1), w])
    gain = center[2] / depth.clamp_min(1.0)
    unit = SIDE / 4
    A = torch.cat([n, -lever[:, None] / unit], 1) * gain[:, None]
    I = torch.eye(3, device=z.device)

    def solve(free):
        a = A * free
        x = z.new_zeros((3, 3))
        for width in (4.0, 2.0, 1.15):
            wt = w / (1 + ((x @ a.T - target) / width).square())
            mat = a.T[None] * wt[:, None]
            solution, _ = torch.linalg.solve_ex(
                mat @ a + 0.04 * I, (mat @ target).unsqueeze(-1)
            )
            x = solution.squeeze(-1)
        return x

    move = solve(z.new_tensor([1, 1, 1]))
    fixed = solve(z.new_tensor([1, 1, 0]))
    s = move[:, 2] / unit
    # Check the held-out half separately and compare against no scale change.
    held_out = w[[1, 0, 2]]

    def score(x):
        shift = (x @ A.T) / (1 + x[:, 2:3] / unit * gain).clamp_min(0.1)
        merit = (held_out / (1 + ((shift - target) / 1.6).square())).sum(1)
        return merit / held_out.sum(1).clamp_min(0.01)

    improve = score(0.8 * move) - torch.maximum(
        score(fixed), score(torch.zeros_like(move))
    )
    valid = (
        move.isfinite().all()
        & (improve.min() > 0.012)
        & ((s * s[-1]) > 0).all()
        & ((s.max() - s.min()) < 0.018)
        & (s[-1].abs() > 0.004)
        & (s.abs().max() < 0.09)
        & (s.abs().max() * center[2] < 0.20 * diameter)
        & (move[:, :2].norm(dim=1).max() < 5.0)
    )
    if not bool(valid):
        return None
    xy = torch.linalg.solve(K[:2, :2], move[-1, :2]) * center[2]
    return 0.80 * (F.pad(xy, (0, 1)) + center * s[-1])


def _orientations(points):
    """Fit an axial model allowing taper. Non-circular sections get sparse trials."""
    span = np.ptp(points, axis=0)
    c = (points.max(0) + points.min(0)) * 0.5
    # Try the most similar pair of lateral extents, including short cylinders.
    a = int(
        np.argmin(
            [
                abs(span[k - 1] - span[k - 2]) / max(span[k - 1], span[k - 2], 1.0e-6)
                for k in range(3)
            ]
        )
    )
    i, j = (a + 1) % 3, (a + 2) % 3
    if min(span) < 1.0e-6 or min(span[i], span[j]) < 0.84 * max(span[i], span[j]):
        return None
    p = points - c
    rows = []
    for h in np.linspace(-0.45, 0.45, 13):
        plane = p[abs(p[:, a] / span[a] - h) < 0.052][:, [i, j]]
        if len(plane) < 16:
            continue
        fit = np.column_stack((2 * plane, np.ones(len(plane))))
        center = np.linalg.lstsq(fit, (plane**2).sum(1), rcond=None)[0][:2]
        radii = np.linalg.norm(plane - center, axis=1)
        r = np.median(radii)
        if not 0.20 * span[i] < r < 0.88 * span[i]:
            continue
        rows.append([h * span[a], *center, np.median(abs(radii - r)) / r])
    axis = np.eye(3)[a]
    circular = False
    if len(rows) >= 2:
        v = np.asarray(rows)
        circular = np.median(v[:, 3]) < 0.038
        if circular:
            beta = np.linalg.lstsq(
                np.column_stack((np.ones(len(v)), v[:, 0])), v[:, 1:3], rcond=None
            )[0]
            if (
                np.linalg.norm(beta[1]) < 0.12
                and np.linalg.norm(beta[0]) < 0.13 * span[i]
            ):
                axis[[i, j]] = beta[1]
                axis /= np.linalg.norm(axis)
                c[[i, j]] += beta[0]
    transverse = np.eye(3)[i] - axis * axis[i]
    transverse /= np.linalg.norm(transverse)
    angles = (
        np.arange(72) * (np.pi / 36)
        if circular
        else (
            np.arange(4)[:, None] * np.pi / 2 + np.deg2rad([0, -8, 8, -16, 16])
        ).flatten()
    )
    rotations = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
    flip = Rotation.from_rotvec(np.pi * transverse).as_matrix()
    return c, np.concatenate((rotations, rotations @ flip))


def _model_color(mesh, device):
    visual = mesh.visual
    if visual.kind == "vertex":
        color = np.asarray(visual.vertex_colors)[:, :3]
        if color.std(0).mean() < 12:
            return None
        return {
            "vertex_rgb": torch.tensor(color, dtype=torch.float32, device=device)[None]
            / 255
        }
    if visual.kind == "texture" and visual.uv is not None:
        im = getattr(visual.material, "image", None)
        if im is None:
            return None
        pixels = np.asarray(im.convert("RGB"))
        dy, dx = (max(1, s // 256) for s in pixels.shape[:2])
        if pixels[::dy, ::dx].reshape(-1, 3).std(0).mean() < 12:
            return None
        return dict(
            uv_map=torch.tensor(
                np.asarray(visual.uv), dtype=torch.float32, device=device
            )[None],
            texture=torch.tensor(pixels, dtype=torch.float32, device=device).permute(
                2, 0, 1
            )[None]
            / 255,
        )
    return None


def _texture_evidence(images, z, scene, initial):
    fg = (z > 0).float()
    observed = scene[3:4] * scene[4:5]
    # Both poses are judged on the common part of the visible object.
    weight = fg * observed * initial
    weight = (F.avg_pool2d(weight, 9, 1, 4) > 0.99) * weight
    total = weight.sum((2, 3), keepdim=True).clamp_min(1)
    w = weight / total

    def channels(x):
        raw = F.avg_pool2d(x, 3, 1, 1)
        avg = raw.mean(1, keepdim=True)
        hue = (raw - avg) / (0.22 + avg)
        fine = raw - F.avg_pool2d(x, 9, 1, 4)
        return torch.cat((raw, hue, fine), 1)

    def standard(x):
        t = channels(x)
        centered = t - (t * w).sum((2, 3), keepdim=True)
        energy = (centered.square() * w).sum((2, 3), keepdim=True)
        return centered / (energy + 0.001).sqrt()

    ncc = (
        (w * standard(images) * standard(scene[:3][None]))
        .sum((2, 3))
        .reshape(-1, 3, 3)
        .mean(-1)
    )
    fit = ncc @ ncc.new_tensor([0.36, 0.28, 0.36])
    overlap = weight.sum((1, 2, 3)) / observed.sum().clamp_min(1)
    similarity = (fg * initial).sum((1, 2, 3)) / torch.maximum(fg, initial).sum(
        (1, 2, 3)
    ).clamp_min(1)
    return torch.stack([fit, ncc[:, 2], overlap, similarity, total.flatten()], 1)


def _phase(vertices, faces, color, bank, rotation, t, K, z, scene):
    center, rotations = bank
    c = t.new_tensor(center)
    options = rotation @ t.new_tensor(rotations)
    pivot = t + rotation @ c
    metrics = []
    limit = max(1, min(24, 2400000 // len(vertices)))
    for r in options.split(limit):
        images, depth = render_crops(
            vertices,
            faces,
            color,
            r,
            pivot - r @ c,
            K[None].expand(len(r), -1, -1),
            SIDE,
        )
        metrics.append(_texture_evidence(images, depth, scene, (z > 0).float()))
    fit, fine, cover, like, size = torch.cat(metrics).T
    evidence = fit + 0.34 * cover + 0.16 * like
    valid = (
        (fit > 0.21)
        & (fit > fit[0] + 0.065)
        & (fine > 0.035)
        & (fine > fine[0] - 0.02)
        & (like > 0.77)
        & (cover > 0.43)
        & (cover > cover[0] - 0.075)
        & (size >= 130)
        & (evidence > evidence[0] + 0.09)
    )
    best = int(evidence.masked_fill(~valid, -torch.inf).argmax())
    if best == 0:
        return None
    # Multiple indistinguishable peaks far apart in rotation are unresolved.
    # Small angular neighbours are expected with a five-degree search grid.
    trace = (options * options[best]).sum((1, 2))
    distant = trace < 1 + 2 * np.cos(np.deg2rad(20.0))
    if bool((valid & distant & (evidence >= evidence[best] - 0.015)).any()):
        return None
    return options[best], pivot - options[best] @ c


@torch.inference_mode()
def refine(view: View, detection: Detection, mesh, info, rows, device, *, prepared=None) -> list[dict]:
    """Recheck up to four leading poses, preserving ranking scores and row order.

    Returns fresh dicts. No sensor Z, other CADs, file names, identities or source
    tags participate. Interfaces use the current camera frame and millimetres.
    """
    result = [dict(r, appearance=dict(scale=False, phase=False)) for r in rows]
    if (
        not rows
        or np.count_nonzero(detection.mask) < 96
        or max(r["score"] for r in rows) <= 0.008
    ):
        return result
    found=None if prepared is None else prepared.get(detection.oid)
    if found is None:
        xyz = np.asarray(mesh.vertices, dtype=float)
        diameter = float(info["diameter"])
        vertices = torch.tensor(xyz, dtype=torch.float32, device=device)
        faces = torch.tensor(np.asarray(mesh.faces), dtype=torch.long, device=device)
        color = None if info.get("symmetries_continuous") else _model_color(mesh, device)
        bank = None if color is None else _orientations(xyz)
        origin = (xyz.min(0) + xyz.max(0)) * 0.5
        if prepared is not None:
            prepared[detection.oid]=vertices,faces,color,bank,origin,diameter
    else:
        vertices,faces,color,bank,origin,diameter=found
    for order, i in enumerate(
        sorted(range(len(rows)), key=lambda i: -rows[i]["score"])[:4]
    ):
        row = result[i]
        R = np.asarray(row["R"], dtype=float).reshape(3, 3)
        t = np.asarray(row["t"], dtype=float).reshape(3)
        center = t + R @ origin
        if not (
            center[2] > diameter and np.isfinite(center).all() and row["score"] > 0.008
        ):
            continue
        kc, left, step = _crop(view, center, diameter)
        if step * SIDE < 42:
            continue
        scene = _observe(view, detection.mask, left, step, device)
        k = vertices.new_tensor(kc)
        r = vertices.new_tensor(R)
        u = vertices.new_tensor(t)
        z = _depth(vertices, faces, r, u, k)
        if not bool(_dice(z, scene) > 0.54):
            continue
        delta = _translation(z, scene, vertices.new_tensor(center), k, diameter)
        if delta is not None:
            proposal = _depth(vertices, faces, r, u + delta, k)
            if bool(_dice(proposal, scene) >= _dice(z, scene) - 0.008):
                u = u + delta
                z = proposal
                row["appearance"]["scale"] = True
                row["t"] = u.tolist()
        if order < 2 and bank is not None:
            candidate = _phase(vertices, faces, color, bank, r, u, k, z, scene)
            if candidate is not None:
                q, v = candidate
                if bool(
                    _dice(_depth(vertices, faces, q, v, k), scene)
                    >= _dice(z, scene) - 0.022
                ):
                    row["appearance"]["phase"] = True
                    row["R"] = q.flatten().tolist()
                    row["t"] = v.tolist()
    return result
