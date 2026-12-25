"""Review ambiguous printed objects at repeated, independently observed sites.

Adapted from the project's v11rgbtexture2 and v11rgbtexture3. Uses a single
Observation with decoded, source-tagged segmentation masks. No lookup by mesh
name or object number, and no other frames. All distances are millimetres.
"""

from __future__ import annotations

from collections import defaultdict, Counter
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from auto6d.appearance import _model_color
from auto6d.edges import _increment
from tools.v11v_phase import render_crops

SIDE = 104
GRID = 4


def shape(xyz):
    """Fit a line to centre estimates of perpendicular sections; allow taper."""
    p = xyz - 0.5 * (xyz.min(0) + xyz.max(0))
    span = np.ptp(xyz, axis=0)
    a = int(np.argmax(span))
    i, j = (a + 1) % 3, (a + 2) % 3
    if (
        min(span) <= 1.0e-6
        or span[a] < 1.12 * max(span[i], span[j])
        or min(span[i], span[j]) < 0.85 * max(span[i], span[j])
    ):
        return
    rows = []
    for h in np.linspace(-0.38, 0.32, 13):
        pts = p[np.abs(p[:, a] / span[a] - h) < 0.026][:, [i, j]]
        if len(pts) < 40:
            continue
        center = np.linalg.lstsq(
            np.column_stack((pts * 2, np.ones(len(pts)))), (pts**2).sum(1), rcond=None
        )[0][:2]
        r = np.linalg.norm(pts - center, axis=1)
        if np.median(r) < 1.0e-6:
            continue
        resid = np.median(np.abs(r - np.median(r))) / np.median(r)
        if resid > 0.05:
            center = 0.5 * (
                np.quantile(pts, 0.02, axis=0) + np.quantile(pts, 0.98, axis=0)
            )
        rows.append([h * span[a], *center, resid])
    if len(rows) < 8:
        return
    v = np.array(rows)
    roundpart = np.median(v[:, 3]) < 0.038
    u = np.column_stack([np.ones(len(v)), v[:, 0]])
    beta = np.linalg.lstsq(u, v[:, 1:3], rcond=None)[0]
    axis = np.eye(3)[a]
    axis[[i, j]] = beta[1].clip(-0.12, 0.12)
    axis /= np.linalg.norm(axis)
    c = 0.5 * (xyz.min(0) + xyz.max(0))
    c[[i, j]] += beta[0]
    # Reversals about a perpendicular axis.
    b = np.eye(3)[i] - axis * axis[i]
    b /= np.linalg.norm(b)
    if roundpart:
        angles = np.arange(72) * np.pi / 36
    else:
        angles = (
            np.arange(4)[:, None] * np.pi / 2 + np.deg2rad([0, -8, 8, -16, 16])
        ).flatten()
    az = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
    rev = Rotation.from_rotvec(np.pi * b).as_matrix()
    return c, np.concatenate([az, az @ rev])


def bank(mesh, info, dev):
    if info.get("symmetries_continuous"):
        return None
    cr = shape(np.asarray(mesh.vertices))
    if cr is None:
        return None

    tex = _model_color(mesh, dev)
    if tex is None:
        return None
    p = torch.tensor(np.asarray(mesh.vertices), device=dev, dtype=torch.float32)
    f = torch.tensor(np.asarray(mesh.faces), device=dev, dtype=torch.long)
    d = float(info["diameter"])
    if "vertex_rgb" in tex:
        color = tex["vertex_rgb"][0]
    else:
        grid = (tex["uv_map"] * 2 - 1) * p.new_tensor([1.0, -1.0])
        color = F.grid_sample(tex["texture"], grid[:, None], align_corners=True)[
            0, :, 0
        ].T
    # A uniformly painted side does not constrain the phase.
    edges = torch.tensor(np.array(mesh.edges_unique), device=dev)
    contrast = (color[edges[:, 0]] - color[edges[:, 1]]).norm(dim=1)
    if (
        float(color.std(0).mean()) < 0.08
        or float((contrast > 0.1).float().mean()) < 0.0625
    ):
        return None
    return p, f, p.new_tensor(cr[0]), d, tex, p.new_tensor(cr[1])


class Region:
    """One CAD per batch. Bit-pack full-resolution masks before device transfer."""

    def __init__(self, dets, dev):
        self.h, self.w = dets[0].mask.shape
        groups = {}
        sources = [groups.setdefault(det.source, len(groups)) for det in dets]
        self.n_sources = len(groups)
        self.source = torch.tensor(sources, device=dev)
        self.area = torch.tensor(
            [np.count_nonzero(d.mask) for d in dets], device=dev, dtype=torch.float32
        )
        self.prior = torch.tensor(
            [d.score for d in dets], device=dev, dtype=torch.float32
        )
        raw = np.stack([np.packbits(d.mask, bitorder="little") for d in dets])
        self.mask = torch.as_tensor(raw, device=dev)

    def at(self, index, xy):
        u, v = xy.round().long().unbind(-1)
        valid = (u >= 0) & (v >= 0) & (u < self.w) & (v < self.h)
        ix = (v * self.w + u).clamp(0, self.w * self.h - 1)
        return valid & ((self.mask[index, ix >> 3] >> (ix & 7)) & 1).bool()


def avg(v, n):
    return F.avg_pool2d(v, n, 1, n // 2, count_include_pad=False)


def channels(img, mask):
    def smooth(x, n):
        return avg(mask * x, n) / avg(mask, n).clamp_min(0.1)

    raw = smooth(img, 3)
    hue = (raw - raw.mean(1, keepdim=True)) / (raw.mean(1, keepdim=True) + 0.25)
    detail = raw - smooth(img, 9)
    return torch.cat([raw, hue, detail], 1)


def ncc(a, b, w):
    # weighted normalized correlations with floors on low energy channels.
    den = w.sum((-2, -1), keepdim=True).clamp_min(1)
    wt = w / den
    u = a - (a * wt).sum((-2, -1), keepdim=True)
    v = b - (b * wt).sum((-2, -1), keepdim=True)
    aa = (wt * u.square()).sum((-2, -1)).reshape(-1, 3, 3)
    bb = (wt * v.square()).sum((-2, -1)).reshape(-1, 3, 3)
    ab = (wt * u * v).sum((-2, -1)).reshape(-1, 3, 3)
    floor = a.new_tensor([0.0016, 0.0008, 0.00055])[None, :, None]
    return (ab / ((aa + floor) * (bb + floor)).sqrt()).mean(-1)


def quality(acc):
    return (acc * acc.new_tensor([0.36, 0.22, 0.42])).sum(-1)


def observation(img, k, centers, dia):
    N = len(centers)
    h, w = img.shape[-2:]
    proj = centers @ k.T
    mid = proj[:, :2] / proj[:, 2:].clamp_min(1)
    span = (
        1.24 * k[:2, :2].diagonal().max() * dia / centers[:, 2].clamp_min(1)
    ).clamp_min(18.0)
    origin = mid - (SIDE - 1) * 0.5 * span[:, None] / SIDE
    kc = k[None].expand(N, -1, -1).clone()
    kc[:, :2, 2] -= origin
    kc[:, :2] *= SIDE / span[:, None, None]
    tick = torch.arange(SIDE, device=img.device)
    xy = torch.stack(torch.meshgrid(tick, tick, indexing="xy"), -1).float()
    coord = origin[:, None, None] + span[:, None, None, None] * xy / SIDE
    grid = (coord + 0.5) * img.new_tensor([2 / w, 2 / h]) - 1
    rgb = F.grid_sample(img[None].expand(N, -1, -1, -1), grid, align_corners=False)
    valid = grid.abs().amax(-1) < 0.99
    return kc, coord, rgb, valid, span, xy


def votes(region, coord, valid, span, rendered):
    pi, mi = torch.cartesian_prod(
        torch.arange(len(coord), device=coord.device),
        torch.arange(len(region.area), device=coord.device),
    ).T
    sub = coord[:, ::GRID, ::GRID].flatten(1, 2)
    silhouette = rendered[:, ::GRID, ::GRID].flatten(1) & valid[
        :, ::GRID, ::GRID
    ].flatten(1)
    m = region.at(mi[:, None], sub[pi])
    inter = (m & silhouette[pi]).sum(-1)
    geom = silhouette[pi].sum(-1)
    area = region.area[mi] / (GRID * span[pi] / SIDE).square()
    recall = inter / area.clamp_min(1)
    dice = 2 * inter / (geom + area).clamp_min(1)
    corr = dice * (0.90 + 0.1 * region.prior[mi].clamp(0, 1)) * (recall > 0.45)
    score = coord.new_zeros(len(coord), len(region.area))
    score[pi, mi] = corr
    values, idx = torch.stack(
        [score * (region.source == s) for s in range(region.n_sources)], 1
    ).max(-1)
    use = (values > 0.285) & (values >= 0.75 * values.amax(1, keepdim=True))
    visible = region.at(idx[:, :, None, None], coord[:, None]) & use[:, :, None, None]
    return valid * (visible.sum(1) / use.sum(1)[:, None, None].clamp_min(1))


def sample(x, uv):
    return F.grid_sample(x, (uv + 0.5) * (2 / SIDE) - 1, align_corners=False)


def grad(x, axis):
    return 0.5 * (x.roll(-1, axis) - x.roll(1, axis))


def track(ctx, R, t, k, rgb, weight, xy):
    """Joint robust SE(3) fit to interior colour or printing, not the silhouette."""
    p, f, c, d, tex, A = ctx
    N = len(t)
    model, z = render_crops(p, f, tex, R, t, k, SIDE)
    w0 = weight[:, None] * (z > 0)
    interior = w0 * (avg(w0, 5) > 0.77)
    I = channels(rgb, w0)
    T = channels(model, (z > 0).float())
    flat = torch.arange(0, SIDE, 2, device=z.device)
    q = xy[::2, ::2]
    hold = ((q[..., 0].long() // 12 + 3 * (q[..., 1].long() // 12)) % 5 == 0)[
        None, None
    ]
    W = interior[:, :, ::2, ::2]
    w = W * (~hold)
    # For each rendered point use its original depth and its true projection rate.
    points = z[:, 0, ::2, ::2, None] * (
        F.pad(q.flatten(0, 1), (0, 1), value=1) @ torch.linalg.inv(k).mT
    ).reshape(N, len(flat), len(flat), 3)
    C = t + R @ c
    rays = F.normalize(C, dim=-1)
    B = torch.eye(3, device=t.device)[None].repeat(N, 1, 1)
    B[:, :, 2] = rays
    rel = (points - C[:, None, None]) / d
    target = T[:, :, ::2, ::2]
    floor = R.new_tensor([0.050] * 3 + [0.039] * 3 + [0.023] * 3)[None, :, None, None]
    den = w.sum((-2, -1), keepdim=True).clamp_min(1.0)

    def norm(x):
        m = (w * x).sum((-2, -1), keepdim=True) / den
        u = x - m
        scale = (
            (w * u.square()).sum((-2, -1), keepdim=True) / den + floor.square()
        ).sqrt()
        return (u / scale).clamp(-2.8, 2.8), scale

    template, _ = norm(target)
    dx = grad(I, 3)
    dy = grad(I, 2)
    feat = torch.cat((I, dx, dy), dim=1)

    def project(H, pivot):
        L = rel.flatten(1, 2) @ H.mT
        X = (pivot[:, None] + d * L).reshape(*points.shape)
        uv = (X.flatten(1, 2) @ k.mT).reshape(*points.shape)
        uv = uv[..., :2] / uv[..., 2:].clamp_min(1.0)
        return X, L, uv

    def obj(X, L, uv):
        photo, gx, gy = sample(feat, uv).chunk(3, dim=1)
        observed, scale = norm(photo)
        residual = observed - template
        valid = (sample(w0, uv) > 0.50) & (uv.abs().amax(-1)[:, None] < SIDE - 2)
        # Image gradient -> 3D tangent, then full rigid Jacobian about mesh centre.
        X = X[:, None]
        dz = X[..., 2].clamp_min(0.1)
        x = gx / scale * k[:, None, None, None, 0, 0]
        y = gy / scale * k[:, None, None, None, 1, 1]
        direction = (
            torch.stack((x, y, -(x * X[..., 0] + y * X[..., 1]) / dz), -1)
            * (d / dz)[..., None]
        )
        J = direction.flatten(1, 3)
        A = torch.cat(
            [
                torch.linalg.cross(L[:, None].expand(-1, 9, -1, -1).flatten(1, 2), J),
                J @ B,
            ],
            -1,
        )
        return A, residual, valid

    idrot = torch.eye(3, device=t.device)[None].expand(N, -1, -1)
    H = idrot
    center = C
    penalty = R.new_tensor([0.004] * 3 + [0.0008] * 2 + [0.00012]).diag()
    # A few pixels of capture radius. Larger motions need a new hypothesis.
    for level in (1.6, 1.1, 0.8, 0.7):
        X, L, uv = project(H, center)
        design, residual, valid = obj(X, L, uv)
        mass = (w * valid / (1 + (residual / level).square())).flatten(1)
        U = design.mT * mass[:, None]
        system = U @ design
        rhs = -U @ residual.flatten(1).unsqueeze(-1)
        damp = system.diagonal(dim1=-2, dim2=-1).mean(1)[:, None, None] * penalty
        delta, code = torch.linalg.solve_ex(
            system + damp + torch.eye(6, device=t.device), rhs
        )
        v = delta[:, :, 0].nan_to_num()
        v = torch.where((code == 0)[:, None], v, 0.0)
        step = (
            v
            / torch.stack(
                [
                    v[:, :3].norm(dim=1) / 0.035,
                    v[:, 3:5].norm(dim=1) / 0.009,
                    v[:, 5].abs() / 0.045,
                ],
                1,
            )
            .amax(1)
            .clamp_min(1)[:, None]
        )
        H = _increment(0.85 * step[:, :3]) @ H
        center = center + 0.85 * d * (B @ step[:, 3:, None]).squeeze(-1)
    _, _, uv = project(H, center)
    corrected = sample(I, uv)
    initial = I[:, :, ::2, ::2]
    overlap = W * (sample(w0, uv) > 0.5)

    def score(mask):
        new = quality(ncc(target, corrected, mask))
        old = quality(ncc(target, initial, mask))
        return new, new - old

    val, dval = score(overlap * hold)
    fit, dfit = score(overlap * (~hold))
    allq, gain = score(overlap)
    keep = (W.sum((-1, -2, -3)) > 90) & ((overlap * hold).sum((-1, -2, -3)) > 20)
    keep &= (
        (dval > 0.005) & (dfit > 0.008) & (gain > 0.013) & (allq > 0.18) & (val > 0.12)
    )
    keep &= overlap.sum((-1, -2, -3)) > 0.87 * W.sum((-1, -2, -3))
    keep &= ((center - C).norm(dim=1) < 0.12 * d) & (center[:, 2] > d * 0.55)
    # A damped move is safer if masks are narrow or the initial pose is close.
    angle = ((H.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5).clamp(-1, 1).acos()
    keep &= angle < 0.105
    result = H @ R
    shift = center - result @ c
    return (
        torch.where(keep[:, None, None], result, R),
        torch.where(keep[:, None], shift, t),
        keep,
        allq - gain,
    )


def score(templates, Z, weight, obs, base):
    fg = (Z > 0).float()
    # Score image agreement on a fixed central foreground; avoid assigning
    # a bright rim of a nearer duplicate to the entire surface.
    vis = fg * weight
    active = (avg(vis, 3) > 0.60) * vis
    model = channels(templates, fg)
    a = model

    def mass(x):
        return x.sum((-1, -2, -3))

    def hue(x):
        return (x - x.mean(dim=1, keepdim=True)) / (0.17 + x.mean(dim=1, keepdim=True))

    # Absolute chromatic agreement disambiguates light and dark ends even
    # when a small visible patch yields an optimistic normalized correlation.
    rel = (hue(templates) - hue(obs[:, :3])).square().mean(1, keepdim=True)
    abscol = mass(active / (1 + rel / 0.045)) / mass(active).clamp_min(1)
    scores = []
    for dx, dy in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]:
        w = active * weight.roll((dx, dy), (-2, -1))
        b = obs.roll((dx, dy), (-2, -1))
        val = ncc(a, b, w)
        scores.append(val - 0.014 * (dx != 0 or dy != 0))
    raw = torch.stack(scores)
    best = (raw * raw.new_tensor([0.31, 0.34, 0.35])).sum(-1).argmax(0)
    part = raw[best, torch.arange(len(fg), device=fg.device)]
    fit = (part * part.new_tensor([0.31, 0.34, 0.35])).sum(-1)
    cover = mass(vis) / mass(weight).clamp_min(1)
    shape = mass(fg * base) / mass(torch.maximum(fg, base)).clamp_min(1)
    return torch.stack(
        [fit, part[:, 0], part[:, 1], part[:, 2], abscol, cover, shape, mass(active)], 1
    )


def choose(metric):
    fit, intensity, hue, detail, absolute, cover, similar, num = metric.unbind(2)
    q = fit + 0.33 * absolute + 0.51 * cover + 0.08 * similar
    gain = q - q[:, :1]
    valid = (
        (similar >= 0.72)
        & (cover >= cover[:, :1] - 0.075)
        & (num > 65)
        & (num > 0.78 * num[:, :1])
    )
    valid &= (fit > 0.105) & (fit > fit[:, :1] + 0.03) & (detail > detail[:, :1] - 0.03)
    best = gain.masked_fill(~valid, -torch.inf).argmax(1)
    row = torch.arange(len(best), device=q.device)
    selected = valid[row, best] & (gain[row, best] > 0.062)
    best = torch.where(selected, best, 0)
    match = metric[row, best]
    return best, match, metric[:, 0], gain[row, best]


@torch.inference_mode()
def evaluate(ctx, ids, rows, region, image, K):
    p, f, c, d, tex, A = ctx
    N = len(ids)
    R = K.new_tensor([rows[j]["R"] for j in ids]).reshape(-1, 3, 3)
    t = K.new_tensor([rows[j]["t"] for j in ids])
    kc, coord, photo, valid, span, xy = observation(image, K, t + R @ c, d)
    _, z = render_crops(p, f, tex, R, t, kc, SIDE)
    weight = votes(region, coord, valid, span, z[:, 0] > 0)[:, None]
    obs = channels(photo, weight)
    chunks = []
    for sub in A.split(max(1, min(64, 2500000 // (N * max(len(p), len(f))), 128 // N))):
        n = len(sub)
        r = R[:, None] @ sub
        shift = (t + R @ c)[:, None] - r @ c
        rgb, Z = render_crops(
            p,
            f,
            tex,
            r.flatten(0, 1),
            shift.flatten(0, 1),
            kc.repeat_interleave(n, 0),
            SIDE,
        )
        x = score(
            rgb,
            Z,
            weight.repeat_interleave(n, 0),
            obs.repeat_interleave(n, 0),
            (z > 0).float().repeat_interleave(n, 0),
        )
        chunks.append(x.reshape(N, n, -1))
    best, match, prev, gain = choose(torch.cat(chunks, 1))
    r = R @ A[best]
    u = t + (R - r) @ c
    fR, ft, go, _ = track(ctx, r, u, kc, photo, weight[:, 0], xy)
    out = torch.cat(
        [
            r.flatten(1),
            u,
            fR.flatten(1),
            ft,
            best[:, None],
            go[:, None],
            gain[:, None],
            match,
            prev,
        ],
        1,
    ).tolist()
    return {j: rec for j, rec in zip(ids, out)}


def _target(row, detections):
    links = row.get("evidence", {}).get("indices", ())
    if len(links) != 1:
        return None
    v, j = links[0]
    if v == 0 and 0 <= j < len(detections) and detections[j].oid == row["obj_id"]:
        return j
    return None


def _sites(observation, rows, ids, masks):
    """Same-CAD evidence from distinct sources at distinct physical positions.

    A second pose for the same visible region must not count as another
    instance, even if the two estimates disagree in distance.
    """
    view = observation.views[0]
    targets = view.detections
    step = max(1, round(max(view.rgb.shape[:2]) / 256))
    summary = {}
    for j in masks:
        d = targets[j]
        m = np.ascontiguousarray(
            d.mask[step // 2 :: step, step // 2 :: step], dtype=np.bool_
        )
        summary[j] = (m, np.count_nonzero(m), d.source)
    occupied = []
    mesh, info = observation.models[rows[ids[0]]["obj_id"]]
    c = np.asarray(mesh.bounds).mean(0)
    for i in ids:
        r = rows[i]
        if r["score"] < 0.08:
            continue
        j = _target(r, targets)
        if j not in summary:
            continue
        m, n, src = summary[j]
        if n < 6:
            continue
        if not any(
            s != src and 2 * np.count_nonzero(m & alt) >= 0.5 * (n + count)
            for alt, count, s in summary.values()
        ):
            continue
        center = np.reshape(r["R"], (3, 3)) @ c + r["t"]
        if any(
            np.linalg.norm(center - pt) < 0.33 * info["diameter"]
            or np.count_nonzero(m & used) > 0.50 * min(n, count)
            for pt, used, count in occupied
        ):
            continue
        occupied.append((center, m, n))
    return len(occupied)


def _apply(row, rec, stats):
    """Damped local SE(3) correction after a winning phase change."""
    turn = bool(rec[24])
    local = turn and bool(rec[25])
    quality, prior = rec[27:35], rec[35:43]
    if not np.isfinite(rec).all():
        return
    if turn:
        rot = np.reshape(rec[:9], (3, 3))
        t = np.asarray(rec[9:12])
        if local:
            correction = Rotation.from_matrix(np.reshape(rec[12:21], (3, 3)) @ rot.T)
            rot = Rotation.from_rotvec(0.65 * correction.as_rotvec()).as_matrix() @ rot
            t = t + 0.65 * (np.asarray(rec[21:24]) - t)
        if (
            t[2] <= 0
            or abs(np.linalg.det(rot) - 1) > 0.002
            or np.abs(rot @ rot.T - np.eye(3)).max() > 0.002
        ):
            return
        row.update(R=rot.ravel().tolist(), t=t.tolist())
        stats["turned"] += 1
        stats["tracked"] += int(local)
    # The visible area limits the impact of a tiny, strongly correlated patch.
    reliable = min(1.0, quality[7] / 500.0) * min(1.0, quality[5] / 0.8)
    delta = min(0.48, max(0.0, quality[0] - prior[0])) if turn else 0.0
    photo = min(0.45, max(0.0, quality[0] - 0.12))
    bias = 1.8 * reliable * (2.3 * delta + 1.4 * photo)
    if bias > 0:
        row["score"] = float(row["score"]) * math.exp(bias)
        stats["rescored"] += 1
    if bias > 0 or turn:
        row["evidence"] = dict(
            row.get("evidence", {}),
            repeated=dict(phase=int(rec[24]), local=local, log_boost=bias),
        )


@torch.inference_mode()
def refine(observation, rows, device):
    """One RGB image and current poses in their original order. No rank truncation."""
    out = [dict(r) for r in rows]
    stats = Counter(active=0, sites=0, tested=0, turned=0, tracked=0, rescored=0)
    if len(observation.views) != 1 or observation.views[0].depth is not None:
        return out, stats
    view = observation.views[0]
    groups = defaultdict(list)
    masks = defaultdict(list)
    for j, det in enumerate(view.detections):
        masks[det.oid].append(j)
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]["score"])[:48]:
        if rows[i]["score"] >= 0.012:
            groups[rows[i]["obj_id"]].append(i)
    active = {}
    for oid, ids in groups.items():
        if (
            sum(rows[i]["score"] >= 0.08 for i in ids) < 3
            or len({view.detections[j].source for j in masks[oid]}) < 2
        ):
            continue
        mesh, info = observation.models[oid]
        if info.get("symmetries_continuous") or mesh.visual.kind not in (
            "vertex",
            "texture",
        ):
            continue
        support = _sites(observation, rows, ids, masks[oid])
        stats["sites"] = max(stats["sites"], support)
        if support >= 3:
            active[oid] = ids
    # A repeated group enables review of other textured objects in the same
    # image. Singles must independently pass the local silhouette and colour
    # checks and can never borrow the other group's pixels.
    if not active:
        return out, stats
    image = None
    for oid, ids in groups.items():
        dets = [view.detections[j] for j in masks[oid]]
        if len({d.source for d in dets}) < 2:
            continue
        mesh, info = observation.models[oid]
        ctx = bank(mesh, info, device)
        if ctx is None:
            continue
        if image is None:
            image = (
                torch.as_tensor(np.ascontiguousarray(view.rgb), device=device)
                .float()
                .permute(2, 0, 1)
                / 255
            )
            k = image.new_tensor(view.K)
        stats["active"] = 1
        region = Region(dets, device)
        stats["tested"] += len(ids)
        for first in range(0, len(ids), 8):
            for i, rec in evaluate(
                ctx, ids[first : first + 8], rows, region, image, k
            ).items():
                _apply(out[i], rec, stats)
    return out, stats
