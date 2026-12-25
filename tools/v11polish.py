"""Optional per-frame RGB-D alignment of fused poses, in millimetres.

Fitting and acceptance use disjoint samples on the native camera grid.  Each
proposal has its own normal equations and its own visibility test.  This step
preserves the detections, object identities, ordering and original scores.
"""

from __future__ import annotations

from itertools import groupby

import torch
import torch.nn.functional as F

from pose6d import v11f_render as render

SIDE = 128
BATCH = 16
STEPS = 5


def _crops(k, depth, gray, pivot, diameter):
    """Fix the two lattices before fitting. No depth or colour interpolation."""
    xy = pivot[:, :2] / pivot[:, 2:].clamp_min(1.0)
    centre = xy @ k[:2, :2].T + k[:2, 2]
    span = k[:2, :2].abs().sum(1).max() * diameter
    span *= (1 + xy.abs().amax(1)) / (pivot[:, 2] - 0.5 * diameter).clamp_min(1)
    stride = 2 * (span / (2 * (SIDE - 12))).ceil().clamp(1, 32).long()
    origin = 2 * torch.round(centre / 2).long() - (SIDE // 2) * stride[:, None]
    # Odd shift close to half of the stride, even when the stride is 4, 8, ...
    shift = 2 * ((stride - 2) // 4) + 1
    coord = torch.arange(SIDE, device=k.device)[None] * stride[:, None]
    h, w = depth.shape

    def sample(start):
        uv = start[:, :, None] + coord[:, None]
        u, v = uv[:, 0, None, :], uv[:, 1, :, None]
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = (v * w + u).clamp(0, h * w - 1)
        matrix = k.expand(len(start), 3, 3).clone()
        matrix[:, :2, 2] -= start
        matrix[:, :2] /= stride[:, None, None]
        z = depth.flatten()[idx].masked_fill(~valid, 0.0)
        intensity = gray.flatten()[idx].masked_fill(~valid, 0.0)
        return matrix, z, intensity, valid

    return sample(origin), sample(origin + shift[:, None])


def _rays(k):
    u = torch.arange(SIDE, device=k.device)
    x = u[None, None, :] - k[:, 0, 2, None, None]
    y = u[None, :, None] - k[:, 1, 2, None, None]
    a, b = k[:, 0, :2, None, None].unbind(1)
    c, d = k[:, 1, :2, None, None].unbind(1)
    det = a * d - b * c
    rx = (d * x - b * y) / det
    ry = (a * y - c * x) / det
    return torch.stack((rx, ry, torch.ones_like(rx)), dim=-1)


def _neighbours(x):
    # Right, left, down and up. Boundary cells are excluded below.
    return torch.stack([x.roll(s, d) for d in (2, 1) for s in (-1, 1)], 1)


def _edges(z, gray, valid):
    near = z[:, None]
    far = _neighbours(z)
    contrast = (gray[:, None] - _neighbours(gray)).abs()
    jump = ((far - near - 4.0) / 10.0).clamp(0, 1)
    colour = ((contrast - 0.07) / 0.18).clamp(0, 1)
    ok = _neighbours(valid) & (near > 0) & ((far == 0) | (far >= near - 2))
    edges = torch.maximum(jump, 0.42 * colour) * ok
    edges[:, :, 0] = edges[:, :, -1] = 0
    edges[:, :, :, 0] = edges[:, :, :, -1] = 0
    return edges


def _rim(model):
    nxt = _neighbours(model)
    rim = (model[:, None] > 0) & ((nxt == 0) | (nxt > model[:, None] + 7))
    rim[:, :, 0] = rim[:, :, -1] = False
    rim[:, :, :, 0] = rim[:, :, :, -1] = False
    return rim


def _edge_search(z, edges):
    """Gather each directed edge along its search line, once per crop."""
    offsets = torch.arange(-2, 3, device=z.device)[None, None, :, None, None]
    y = torch.arange(SIDE, device=z.device)
    dx = y.new_tensor([1, -1, 0, 0])[None, :, None, None, None]
    dy = y.new_tensor([0, 0, 1, -1])[None, :, None, None, None]
    cols = y[None, None, None, None, :] + offsets * dx
    rows = y[None, None, None, :, None] + offsets * dy
    pos = (cols + SIDE * rows).clamp(0, SIDE**2 - 1)
    data = z.flatten(1)[:, pos[0]]
    strength = (
        edges.flatten(2)
        .gather(2, pos.flatten(2).expand(len(z), -1, -1))
        .reshape_as(data)
    )
    return data, strength, offsets.float()


def _system(q, n, residual, weight):
    a = torch.cat((torch.linalg.cross(q, n), n), -1).flatten(1, 2)
    atw = (a * weight.flatten(1)[:, :, None]).mT
    return atw @ a, atw @ residual.flatten(1)[:, :, None]


def _increment(w):
    x, y, z = w.unbind(-1)
    a = torch.zeros_like(x)
    m = torch.stack((a, -z, y, z, a, -x, -y, x, a), -1).view(-1, 3, 3)
    angle = w.norm(dim=1)[:, None, None] / torch.pi
    return (
        torch.eye(3, device=w.device, dtype=w.dtype)
        + torch.sinc(angle) * m
        + 0.5 * torch.sinc(angle * 0.5).square() * (m @ m)
    )


def _step(model, z, k, rays, search, pivot, length, inside):
    """Point-to-plane and directed contour constraints about the CAD centre."""
    xyz = model[..., None] * rays
    q = (xyz - pivot[:, None, None]) / length[:, None, None, None]
    dx = xyz.roll(-1, 2) - xyz.roll(1, 2)
    dy = xyz.roll(-1, 1) - xyz.roll(1, 1)
    n = F.normalize(torch.linalg.cross(dx, dy), dim=-1)
    cosine = (n * rays).sum(-1)
    sigma = 1.0 + 0.0025 * model
    delta = z - model
    lo = -F.max_pool2d(-model[:, None], 3, 1, 1)[:, 0]
    hi = F.max_pool2d(model[:, None], 3, 1, 1)[:, 0]
    surface = inside & (lo > 0) & (hi - lo < 4 * sigma) & (cosine.abs() > 0.25)
    plane = surface & (z > 0) & (delta >= -2.8 * sigma) & (delta < 3.3 * sigma)
    residual = delta * cosine
    weight = plane / (1 + (residual / sigma).square())
    h, g = _system(q, n, residual, weight)

    # A candidate contour needs compatible measured foreground depth.
    # Exclude boundaries belonging to a closer occluder.
    sample, signal, offset = search
    diff = (sample - model[:, None, None]) / sigma[:, None, None]
    votes = (
        signal * (diff.abs() < 2.6) / (1 + 0.4 * diff.square() + 0.18 * offset.square())
    )
    mass = votes.sum(2)
    displacement = (votes * offset).sum(2) / mass.clamp_min(1e-5)
    visible = inside & ((z == 0) | (delta >= -2.8 * sigma))
    confidence = _rim(model) * mass.clamp_max(1) * visible[:, None]
    for axis in range(2):
        i = 2 * axis
        plus, minus = confidence[:, i], confidence[:, i + 1]
        w = plus + minus
        shift = (
            plus * displacement[:, i] - minus * displacement[:, i + 1]
        ) / w.clamp_min(1e-5)
        f = k[:, axis, axis, None, None]
        target = shift * model / f
        # Directional derivative of u or v in a general pinhole camera.
        xy = (k[:, axis, :2, None, None] / f[:, None]).movedim(1, -1)
        xy = xy.expand_as(rays[..., :2])
        normal = torch.cat((xy, -(xy * rays[..., :2]).sum(-1, keepdim=True)), -1)
        strength = 0.85 * w / (1 + (target / 4.0).square())
        dh, dg = _system(q, normal, target, strength)
        h += dh
        g += dg

    count = weight.sum((1, 2))
    damp = (0.006 * count + 1.0)[:, None, None] * torch.eye(6, device=z.device)
    sol, status = torch.linalg.solve_ex(h + damp, g, check_errors=False)
    sol = sol.squeeze(-1)
    supported = (count >= 64) & (status == 0) & sol.isfinite().all(1)
    angular, shift = torch.where(supported[:, None], sol, 0.0).split(3, 1)
    angular = angular / length[:, None]
    # A silhouette can jump a full sampled pixel (often ~2 mm) even when
    # depth alignment is already accurate. Limit axial motion separately.
    lateral = shift[:, :2].norm(dim=1) / 2.0
    axial = shift[:, 2].abs() / 1.3
    ratio = torch.maximum(angular.norm(dim=1) / 0.02, torch.maximum(lateral, axial))
    rate = (0.88 / ratio.clamp_min(1))[:, None]
    return _increment(angular * rate), shift * rate, supported


def _evidence(model, depth, edges, reference=None):
    def total(x):
        return x.flatten(1).sum(1)

    d = (depth - model) / (1.0 + 0.0025 * model)
    fg = model > 0
    visible = fg & (depth > 0) & (d >= -3)
    near = visible & (d < 3)
    count = total(visible).clamp_min(1)
    score = total(visible / (1 + d.square())) / count
    free = total(visible * ((d - 2) / 2).clamp(0, 1)) / count
    support = total(near)
    cover = support / total(fg).clamp_min(1)
    # Check directed rim precision and reverse overlap. The original image
    # edges remain in the denominator even if the new pose moves away.
    near_rim = F.max_pool2d(near[:, None].float(), 3, 1, 1)
    rim = _rim(model) * near_rim
    if reference is None:
        reference = edges * near_rim
    direct = total(rim * (edges + F.max_pool2d(edges, 3, 1, 1)) * 0.5) / (
        total(rim) + 4
    )
    reverse = total(reference * (rim + F.max_pool2d(rim, 3, 1, 1)) * 0.5) / (
        total(reference) + 4
    )
    return (score, free, support, cover, direct, reverse), reference


def _accept(base, proposal, z, edges):
    before, reference = _evidence(base, z, edges)
    after, _ = _evidence(proposal, z, edges, reference)
    fit, free, n, cover, fw, rv = before
    f, bad, m, fraction, direct, reverse = after
    enough = (n >= 80) & (fit > 0.24) & (cover >= 0.21) & (free < 0.18)
    depth_gain = f - fit
    edge_gain = (direct - fw + reverse - rv) / 2
    improves = ((depth_gain > 0.010) & (edge_gain > -0.010)) | (
        (edge_gain > 0.025) & (depth_gain > -0.002)
    )
    safe = (m >= 0.975 * n) & (fraction >= cover - 0.02) & (bad <= free + 0.008)
    safe &= (direct >= fw - 0.025) & (reverse >= rv - 0.025)
    return enough, improves & safe & enough


def _fit(project, k, depth, gray, rotation, translation, centre, diameter):
    start = translation + (rotation @ centre[..., None]).squeeze(-1)
    train, test = _crops(k, depth, gray, start, diameter)
    matrix, z, intensity, valid = train
    rays = _rays(matrix)
    search = _edge_search(z, _edges(z, intensity, valid))
    inside = valid.clone()
    inside[:, :4] = inside[:, -4:] = False
    inside[:, :, :4] = inside[:, :, -4:] = False
    r, pivot = rotation, start
    t = translation
    live = torch.ones(len(z), device=z.device, dtype=torch.bool)
    for _ in range(STEPS):
        model = project(matrix, r, t)
        turn, shift, ok = _step(
            model, z, matrix, rays, search, pivot, 0.30 * diameter, inside
        )
        live &= ok
        pivot = pivot + shift
        r = turn @ r
        t = pivot - (r @ centre[..., None]).squeeze(-1)

    matrix, z, intensity, valid = test
    before = project(matrix, rotation, translation)
    after = project(matrix, r, t)
    enough, accept = _accept(before, after, z, _edges(z, intensity, valid))
    delta = (pivot - start).norm(dim=1)
    accept &= live & (delta <= 0.05 * diameter) & (delta <= 4.0)
    accept &= (r - rotation).square().sum((1, 2)) < 0.012
    accept &= r.isfinite().all((1, 2)) & t.isfinite().all(1) & (t[:, 2] > 0)
    return r, t, live & enough, accept


def _batch(k, depth, gray, assets, poses):
    groups, centres, sizes = [], [], []
    for oid, rows in groupby(range(len(poses)), key=lambda i: poses[i]["obj_id"]):
        ids = list(rows)
        p, faces, c, _, _, _, d = assets.cad(oid)[0]
        groups.append((slice(ids[0], ids[-1] + 1), p, faces))
        centres.append(c.expand(len(ids), 3))
        sizes.extend([d] * len(ids))

    def project(matrix, r, t):
        out = []
        for sl, p, faces in groups:
            projected = render.project(p, r[sl], t[sl], matrix[sl])
            out.append(render.raster(projected, faces, SIDE)[0])
        return torch.cat(out)

    initial = k.new_tensor([list(p["R"]) + list(p["t"]) for p in poses])
    return _fit(
        project,
        k,
        depth,
        gray,
        initial[:, :9].reshape(-1, 3, 3),
        initial[:, 9:],
        torch.cat(centres),
        k.new_tensor(sizes),
    )


@torch.inference_mode()
def refine(frame, assets, poses):
    """Take one frame, a CAD provider and the numeric output of v11w_post.finalize."""
    output = [dict(row) for row in poses]
    stats = dict(total=len(poses), accepted=0, supported=0, batches=0, objects=0)
    if not poses:
        return output, stats
    if len({(r["scene_id"], r["im_id"]) for r in poses}) != 1:
        raise ValueError("Expected poses for a single frame")
    stats["objects"] = len({r["obj_id"] for r in poses})
    rgb, depth, k = frame
    if depth is None:
        return output, stats
    with torch.autocast(depth.device.type, enabled=False):
        k = k.float()
        z = depth[0, 0].float()
        z = torch.where(z.isfinite() & (z > 0) & (z != 65535), z, 0.0)
        gray = (
            rgb[0].float() * z.new_tensor([0.299, 0.587, 0.114])[:, None, None]
        ).sum(0)
        order = sorted(range(len(poses)), key=lambda i: poses[i]["obj_id"])
        batches = []
        for first in range(0, len(order), BATCH):
            block = [poses[i] for i in order[first : first + BATCH]]
            r, t, enough, ok = _batch(k, z, gray, assets, block)
            batches.append(
                torch.cat((r.flatten(1), t, enough[:, None], ok[:, None]), 1)
            )
        stats["batches"] = len(batches)
        for i, values in zip(order, torch.cat(batches).tolist(), strict=True):
            stats["supported"] += int(values[12])
            if values[13]:
                output[i].update(R=values[:9], t=values[9:12])
                stats["accepted"] += 1
    return output, stats
