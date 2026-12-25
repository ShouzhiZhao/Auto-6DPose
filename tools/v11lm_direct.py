"""Guarded native-grid alignment using depth and rendered CAD appearance, in mm."""

import torch
import torch.nn.functional as F
from pose6d import v11f_render as render
from . import v11polish as pol
from .v11f_roles_model import _local

SIDE = 160
_rays = _local(pol._rays, SIDE=SIDE)
_search = _local(pol._edge_search, SIDE=SIDE)


def crop(k, z, gray, c, d):
    xy = c[:, :2] / c[:, 2:].clamp_min(1)
    xy = xy @ k[:2, :2].T + k[:2, 2]
    step = (
        (
            k[:2, :2].abs().sum(-1).max()
            * d
            / (c[:, 2] - 0.5 * d).clamp_min(1)
            / (SIDE - 16)
        )
        .ceil()
        .clamp(1, 16)
        .long()
    )
    start = xy.round().long() - step[:, None] * (SIDE // 2)
    mat = k.expand(len(c), 3, 3).clone()
    mat[:, :2, 2] -= start
    mat[:, :2] /= step[:, None, None]
    idx = torch.arange(SIDE, device=z.device)
    uv = start[:, :, None] + step[:, None, None] * idx
    u, v = uv[:, 0, None, :], uv[:, 1, :, None]
    height, width = z.shape
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ids = (v * width + u).clamp(0, height * width - 1)
    return mat, z.flatten()[ids] * valid, gray.flatten()[ids] * valid, valid


def draw(parts, k, r, t, color):
    layers = []
    intensities = []
    for sl, cad in parts:
        p, f, _, tex = cad[:4]
        pt = render.project(p, r[sl], t[sl], k[sl])
        z, ix = render.raster(pt, f, SIDE)
        layers.append(z)
        if color and ("vertex_rgb" in tex or "texture" in tex and "uv_map" in tex):
            b, v, u = torch.where(ix >= 0)
            tri = f[ix[b, v, u].long()].long()
            xyz = pt[b[:, None], tri]
            w = render.barycentric(xyz, tri, u, v)
            rgb = render._color(tex, tri, w)
            g = torch.zeros_like(z)
            g[b, v, u] = rgb @ rgb.new_tensor([0.299, 0.587, 0.114])
            intensities.append(g.nan_to_num())
        else:
            intensities.append(torch.zeros_like(z))
    return torch.cat(layers), torch.cat(intensities)


def photo(model, z, grey, tex):
    # Robust local brightness/contrast compensation. No residual where
    # either surface or measured depth is absent or a foreground object occludes.
    close = (model > 0) & (z > 0) & ((z - model).abs() < 3.0 * (1.0 + 0.0025 * model))
    inner = F.max_pool2d((~close).float(), 3, 1, 1) == 0
    sums = F.avg_pool2d(
        torch.stack(
            [
                close.float(),
                grey * close,
                tex * close,
                grey.square() * close,
                tex.square() * close,
            ],
            1,
        ),
        11,
        1,
        5,
    )
    count = sums[:, :1].clamp_min(0.02)
    mean = sums[:, 1:3] / count
    spread = (sums[:, 3:] / count - mean.square()).clamp_min(0).sqrt()
    norm = (torch.stack((grey, tex), 1) - mean) / (spread + 0.03)
    a, b = norm.clamp(-2.5, 2.5).unbind(1)
    trust = (spread.amin(1) / 0.07).clamp_max(1.0) * inner * (count[:, 0] > 0.5)
    err = b - a
    return a, b, trust, err


def gradient(a):
    return (
        torch.stack((a.roll(-1, 2) - a.roll(1, 2), a.roll(-1, 1) - a.roll(1, 1)), -1)
        * 0.5
    )


def motion(model, tex, z, grey, k, rays, pivot, d, visible, appearance):
    xyz = model[..., None] * rays
    q = (xyz - pivot[:, None, None]) / (0.30 * d)[:, None, None, None]
    n = F.normalize(
        torch.linalg.cross(
            xyz.roll(-1, 2) - xyz.roll(1, 2), xyz.roll(-1, 1) - xyz.roll(1, 1)
        ),
        dim=-1,
    )
    cosine = (n * rays).sum(-1)
    sigma = 1 + 0.0025 * model
    delta = z - model
    lo = -F.max_pool2d(-model, 3, 1, 1)
    hi = F.max_pool2d(model, 3, 1, 1)
    live = (
        visible
        & (lo > 0)
        & (hi - lo < 3.5 * sigma)
        & (cosine.abs() > 0.30)
        & (z > 0)
        & (delta.abs() < 3 * sigma)
    )
    residual = delta * cosine
    w = live / (1 + (residual / sigma).square())
    H, g = pol._system(q, n, residual, w)
    if appearance:
        a, b, trust, err = photo(model, z, grey, tex)
        # Symmetric image derivatives and a bounded displacement per iteration.
        x, y = gradient(a), gradient(b)
        grad = (x + y) * 0.5
        mag = grad.norm(dim=-1).clamp_min(0.1)
        tangent = (grad / mag[..., None]) @ k[:, None, :2, :2]
        normal = torch.cat(
            (tangent, -(tangent * rays[..., :2]).sum(-1, keepdim=True)), -1
        )
        scale = normal.norm(dim=-1).clamp_min(1.0)
        normal = normal / scale[..., None]
        target = err / mag * model / scale
        weight = (
            trust
            * visible
            * (mag > 0.17)
            * ((x * y).sum(-1) > 0)
            / (1 + err.square() + (0.35 * target).square())
        )
        a, b = pol._system(q, normal, target.clamp(-4, 4), weight)
        H += 1.4 * a
        g += 1.4 * b
    count = w.sum((1, 2))
    damp = (0.005 * count + 2.0)[:, None, None] * torch.eye(6, device=z.device)
    sol, flag = torch.linalg.solve_ex(H + damp, g)
    ok = (flag == 0) & (count >= 90) & torch.isfinite(sol).all((1, 2))
    rot, shift = torch.where(ok[:, None], sol[..., 0], 0.0).split(3, 1)
    rot = rot / (0.30 * d[:, None])
    rate = 0.8 / torch.maximum(
        rot.norm(dim=1) / 0.014, shift.norm(dim=1) / 1.25
    ).clamp_min(1.0)
    return pol._increment(rot * rate[:, None]), shift * rate[:, None], ok


def evidence(model, tex, z, gray, test):
    diff = (z - model) / (1 + 0.0025 * model)
    mask = (model > 0) & (z > 0) & test
    vis = mask & (diff >= -3)
    match = vis & (diff < 3)

    def total(x):
        return x.sum((1, 2))

    size = total(vis).clamp_min(1)
    fit = total(vis / (1 + diff.square())) / size
    bad = total(vis * ((diff - 2) / 2).clamp(0, 1)) / size
    a, b, w, err = photo(model, z, gray, tex)
    w = w * test
    score = total(w * (1 / (1 + err.square()))) / (total(w) + 8)
    return fit, bad, total(match), score, total(w)


def batch(k, z, grey, db, poses, appearance):
    from itertools import groupby

    parts = []
    centres = []
    sizes = []
    for oid, indices in groupby(range(len(poses)), key=lambda i: poses[i]["obj_id"]):
        ids = list(indices)
        cad = db.cad(oid)[0]
        parts.append((slice(ids[0], ids[-1] + 1), cad))
        centres.extend([cad[2]] * len(ids))
        sizes.extend([cad[-1]] * len(ids))
    c = torch.stack(centres)
    d = k.new_tensor(sizes)
    a = k.new_tensor([list(p["R"]) + list(p["t"]) for p in poses])
    r0, t0 = a[:, :9].reshape(-1, 3, 3), a[:, 9:]
    ctr = t0 + (r0 @ c[..., None])[..., 0]
    mat, depth, gray, live = crop(k, z, grey, ctr, d)
    rays = _rays(mat)
    u = torch.arange(SIDE, device=z.device)
    train = (3 * u[:, None] + u[None, :]) % 5 != 0
    live[:, :4] = live[:, -4:] = False
    live[:, :, :4] = live[:, :, -4:] = False
    fit = live & train
    test = live & ~train
    r, t, pivot = r0, t0, ctr
    success = torch.ones(len(r), device=z.device, dtype=torch.bool)
    for it in range(6):
        model, tex = draw(parts, mat, r, t, appearance)
        if it == 0:
            initial = evidence(model, tex, depth, gray, test)
        dr, dt, ok = motion(
            model, tex, depth, gray, mat, rays, pivot, d, fit, appearance
        )
        success &= ok
        pivot = pivot + dt
        r = dr @ r
        t = pivot - (r @ c[..., None])[..., 0]
    after = evidence(*draw(parts, mat, r, t, appearance), depth, gray, test)
    fit0, free0, n0, app0, wt0 = initial
    fit1, free1, n1, app1, wt1 = after
    stronger = (fit1 > fit0 + 0.004) & (app1 >= app0 - 0.008)
    texture = (
        (wt0 > 20) & (wt1 >= wt0 * 0.94) & (app1 > app0 + 0.008) & (fit1 > fit0 - 0.004)
    )
    safe = (
        (n0 >= 50)
        & (fit0 > 0.24)
        & (free0 < 0.20)
        & (free1 <= free0 + 0.006)
        & (n1 >= n0 * 0.977)
    )
    safe &= (pivot - ctr).norm(dim=-1) <= torch.minimum(0.035 * d, d.new_tensor(4.0))
    safe &= (
        ((r - r0).square().sum((1, 2)) < 0.008)
        & torch.isfinite(t).all(1)
        & (t[:, 2] > 0)
    )
    return torch.cat(
        (r.flatten(1), t, (safe & success & (stronger | texture))[:, None]), 1
    ).tolist()


@torch.inference_mode()
def align(frame, db, poses, appearance=True):
    rgb, z, k = frame
    grey = (rgb[0] * rgb.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0)
    out = list(poses)
    order = sorted(
        (i for i, g in enumerate(poses) if g["score"] > 0.05),
        key=lambda i: poses[i]["obj_id"],
    )
    count = 0
    for j in range(0, len(order), 16):
        ids = order[j : j + 16]
        results = batch(k, z[0, 0], grey, db, [poses[i] for i in ids], appearance)
        for i, item in zip(ids, results, strict=True):
            if item[-1]:
                out[i] = dict(poses[i], R=item[:9], t=item[9:12])
                count += 1
    return out, count
