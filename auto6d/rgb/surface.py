"""Transfer a render calibration to each independent single-image observation.
No camera collection, model directory or past frame participates. Millimetres.
"""

from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from pose6d import v11f_render as render

N = 120


class Region:
    def __init__(self, view, device):
        self.h, self.w = view.rgb.shape[:2]
        self.ids = defaultdict(list)
        sources = {}
        for j, d in enumerate(view.detections):
            self.ids[d.oid].append(j)
            sources.setdefault(d.source, len(sources))
        self.count = len(sources)
        self.source = torch.tensor(
            [sources[d.source] for d in view.detections], device=device
        )
        self.prior = torch.tensor(
            [d.score for d in view.detections], device=device, dtype=torch.float32
        )
        self.area = torch.tensor(
            [np.count_nonzero(d.mask) for d in view.detections],
            device=device,
            dtype=torch.float32,
        )
        # Pack bitmaps in bytes so large cameras and many detections stay bounded.
        self.bits = torch.as_tensor(
            np.stack([np.packbits(d.mask, axis=1) for d in view.detections]),
            device=device,
        )

    def at(self, index, xy):
        x, y = xy.round().long().unbind(-1)
        valid = (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        value = self.bits[index, y.clamp(0, self.h - 1), x.clamp(0, self.w - 1) // 8]
        return valid & (((value >> (7 - x % 8)) & 1) > 0)


# Visible-surface sampling and 2D nonmaximum suppression from v11rgbfocus_fuse.
def median(x, live):
    return x.masked_fill(~live, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()


def samples(R, t, d, a, labels, bank, region, K, fields):
    n = len(labels)
    C = t + (R @ a[..., None]).squeeze(-1)
    pix = C @ K.T
    mid = pix[:, :2] / pix[:, 2:].clamp_min(1)
    span = (1.38 * K[0, 0] * d / C[:, 2].clamp_min(1)).clamp_min(16)
    rate = span / N
    org = mid - rate[:, None] * ((N - 1) * 0.5)
    kc = K[None].expand(n, -1, -1).clone()
    kc[:, :2, 2] -= org
    kc[:, :2] /= rate[:, None, None]
    z = t.new_zeros(n, N, N)
    for label in sorted(set(labels)):
        v, f = bank[label][:2]
        idx = [i for i, q in enumerate(labels) if q == label]
        batch = max(1, 2500000 // len(v))
        for k in range(0, len(idx), batch):
            b = idx[k : k + batch]
            z[b] = render.raster(render.project(v, R[b], t[b], kc[b]), f, N)[0]
    pairs = [(i, j) for i, l in enumerate(labels) for j in region.ids[l]]
    assert pairs
    pi, mi = torch.tensor(pairs, device=z.device).T
    g = torch.arange(1, N, 3, device=z.device, dtype=z.dtype)
    uv = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    xy = org[:, None] + uv * rate[:, None, None]
    grid = (xy + 0.5) * t.new_tensor([2 / region.w, 2 / region.h]) - 1.0
    valid = (grid.abs() <= 0.996).all(-1)
    Z = z[:, 1::3, 1::3].flatten(1)
    sil = (Z > 0) & valid
    pix_mask = region.at(mi[:, None], xy[pi])
    inter = (sil[pi] & pix_mask).sum(-1)
    area = (region.area[mi] / (3 * rate[pi]).square()).maximum(pix_mask.sum(-1).float())
    size = sil.sum(-1)[pi]
    cover = inter / area.clamp_min(1)
    frac = inter / size.clamp_min(1)
    quality = (
        (inter * 1.3 / (area + size).clamp_min(1) + 0.35 * cover)
        * (cover > 0.38)
        * (frac > 0.08)
    )
    table = z.new_zeros(n, len(region.area))
    table[pi, mi] = quality * (0.90 + 0.1 * region.prior[mi].clamp(0, 1))
    q, ids = torch.stack(
        [table * (region.source == j) for j in range(region.count)], 1
    ).max(-1)
    high = q.amax(-1)
    good = (q > 0) & (q >= high[:, None] * 0.80)
    chosen = region.at(ids[:, :, None], xy[:, None]) & good[..., None]
    count = chosen.sum(1)
    live = sil & (count * 2 >= good.sum(1)[:, None].clamp_min(1))
    inner = F.avg_pool2d(live.float().view(n, 1, 40, 40), 3, 1, 1).flatten(1) > 0.89
    inner &= live
    use = torch.where((inner.sum(-1) >= 60)[:, None], inner, live)
    p = F.grid_sample(fields[None], grid[None], mode="bilinear", align_corners=False)[
        0
    ].transpose(0, 1)
    A = p[:, 0:2].mean(1)
    B = p[:, 2:4].mean(1)
    live = use & (A > 0.01) & (B > 0.005)
    visibility = live.sum(-1) / sil.sum(-1).clamp_min(1)
    strength = (live.sum(-1) / 160).clamp(0, 1) * high * visibility.clamp(0, 0.6) / 0.60
    return dict(
        mid=mid,
        span=span,
        Z=Z,
        A=A,
        B=B,
        valid=live,
        q=high,
        visibility=visibility,
        strength=strength,
        va=median((p[:, 0] - p[:, 1]).abs(), live),
        vb=median((p[:, 2] - p[:, 3]).abs(), live),
        C=C,
        agreement=good.sum(-1),
        conf=median(p[:, 4:].mean(1), live),
    )


def anchor_weights(q, y, d, ratios):
    mid = y["mid"]
    spread = (y["span"][:, None] + y["span"][None, :]) * 0.5
    dist = torch.cdist(
        mid, mid, compute_mode="donot_use_mm_for_euclid_dist"
    ) / spread.clamp_min(1)
    same = dist < 0.20
    mass = (
        q.clamp(0, 1).pow(1.35)
        * y["strength"]
        * (0.70 + 0.30 * (y["agreement"] / 2.0).clamp_max(1))
    )
    # Cap support contributed by any single position even under many labels.
    order = torch.argsort(mass, descending=True, stable=True).argsort()
    other = (order[None] < order[:, None]) & same
    w = mass * ~other.any(-1)
    w *= 1 / (1 + (y["va"] / 0.08).square())
    mean = lambda p, a: (p * a).sum() / a.sum().clamp_min(1.0e-7)
    center = mean(ratios, w)
    for radius in [0.12, 0.07, 0.045]:
        local = w / (1 + ((ratios - center) / radius).square())
        center = mean(ratios, local)
    w = local
    total = w.sum()
    count = total.square() / w.square().sum().clamp_min(1e-8)
    return w, center, count


def measurements(obs, rows, z):
    v = obs.views[0]
    device = z.device
    labels = [r["obj_id"] for r in rows]
    r = z.new_tensor([row["R"] for row in rows]).reshape(-1, 3, 3)
    t = z.new_tensor([row["t"] for row in rows])
    q = z.new_tensor([row["score"] for row in rows])
    bank = {}
    for o in set(labels):
        mesh, info = obs.models[o]
        bank[o] = (
            z.new_tensor(np.asarray(mesh.vertices)),
            torch.as_tensor(np.array(mesh.faces), device=device, dtype=torch.int32),
            z.new_tensor(mesh.bounds.mean(0)),
            float(info["diameter"]),
        )
    d = z.new_tensor([bank[o][3] for o in labels])
    offset = torch.stack([bank[o][2] for o in labels])
    region = Region(v, device)
    fields = torch.cat([z, z, torch.ones_like(z)])
    pieces = []
    for j in range(0, len(rows), 24):
        sl = slice(j, j + 24)
        pieces.append(
            samples(
                r[sl],
                t[sl],
                d[sl],
                offset[sl],
                labels[sl],
                bank,
                region,
                z.new_tensor(v.K),
                fields,
            )
        )
    y = {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}
    live = y["valid"]
    m = median
    measured = y["A"].clamp_min(0.01)
    target = y["Z"].clamp_min(0.1) * 0.001
    logs = (measured / target).log()
    ratio = m(logs, live)
    mad = m((logs - ratio[:, None]).abs(), live)
    disagreement = y["va"] / m(measured, live).clamp_min(0.01)
    y["va"] = disagreement
    w, mean, count = anchor_weights(q, y, d, ratio)
    spread = (w * (ratio - mean).abs()).sum() / w.sum().clamp_min(0.00001)
    ok = (w.sum() > 0.18) & (count > 1.6)
    conf = (
        (y["strength"] / 0.40).clamp(0, 1)
        / (1.0 + (mad / 0.055).square())
        / (1.0 + (disagreement / 0.09).square())
    )
    global_conf = (1.0 / (1.0 + (spread / 0.10).square())) * ok
    dx = y["C"]
    data = torch.cat(
        [
            dx,
            d[:, None],
            torch.stack(
                [
                    ratio,
                    mad,
                    disagreement,
                    conf,
                    w,
                    mean.expand_as(w),
                    global_conf.expand_as(w),
                ],
                -1,
            ),
        ],
        1,
    )
    assert data.isfinite().all()
    return data.tolist()


def estimate(values):
    if not len(values):
        return 0.0, 0.0
    a = np.asarray(values)
    m = np.median(a)
    mad = np.median(abs(a - m))
    w = max(0.005, 2.25 * mad)
    return float(0.60 * m + 0.4 * np.clip(a, m - w, m + w).mean()), float(mad)


def calibration(trials):
    valid = [
        v
        for v in trials
        if abs(v["error"]) < 0.10 and v["fit"] > 0.68 and v["quality"] > 0.08
    ]
    good = len(valid) >= 5 and all(
        sum(v["f"] == f for v in valid) >= 2 for f in (540, 1050)
    )
    x = [v["error"] for v in valid]
    m, mad = estimate(x)
    shift = -m * m**2 / (m**2 + 0.001**2 + mad**2 / 4)
    return (float(np.clip(shift, -0.015, 0.015)), x) if good else (0.0, [])


def offsets(rows, calib, mode):
    per = {k: v[0] for k, v in calib.items()}
    if mode == "local":
        return per
    active = {p["obj_id"] for p in rows if p["score"] >= 0.16 and p["obj_id"] in calib}
    chosen = [
        k for k, (_, x) in calib.items() if x and (mode == "observed" or k in active)
    ]
    errors = [e for k in chosen for e in calib[k][1]]
    if len(chosen) < 3:
        return per
    m, mad = estimate(errors)
    shared = -7.5 * m * m**2 / (m * m + 0.0008**2 + mad**2 / max(1, len(errors)))
    # Trust sign only when trials support a nonzero bias. Each mesh contributes once.
    cap = min(0.04, 0.03 * len(errors) / 32)
    weight = min(1.0, max(0.0, (len(errors) - 16) / 25))
    common = float(np.clip(shared, -cap, cap))
    return {
        k: ((1 - weight) * v[0] + weight * common if v[1] else 0.0)
        for k, v in calib.items()
    }


def correct(rows, features, calib):
    """Combine single-image independent depth anchors and isolated-site uncertainty."""
    biases = offsets(rows, calib, "local")
    total = max(1e-8, sum(x[-3] for x in features))
    support = defaultdict(int)
    for row, x in zip(rows, features, strict=True):
        if row["score"] > 0.08 and x[-3] > 0.025:
            support[row["obj_id"]] += 1
    repeated = max(support.values(), default=0) >= 3
    result = []
    for row, x in zip(rows, features, strict=True):
        o = row["obj_id"]
        ray = np.array(x[:3])
        if ray[2] <= 0:
            result.append(dict(row))
            continue
        d, v, mad, disp, conf, w, common, group = x[3:]
        ratio = min(0.55, w / total)
        relative = (v - common) * (1 - ratio) ** (-0.80)
        size = d / ray[2]
        bias = biases.get(o, 0.0)
        anchor = relative if group > 0 else v - bias
        reliability = group * min(1.0, conf * 2)
        if o not in calib:
            shift = 0.0
            match = 1 / (1 + (relative / (0.06 + mad + disp * 0.5)) ** 2)
            noise = 1 / (1 + (mad / 0.03) ** 2 + (disp / 0.08) ** 2)
            change = 1.25 * reliability * (0.66 * (match - 0.60) + 0.34 * (noise - 0.7))
        else:
            if group > 0:
                shift = (0.40 if repeated else 0.14) * anchor * group * conf
            else:
                amp = 0.06 if calib[o][1] else 0.48
                shift = amp * anchor * conf / (1 + (anchor / 0.45) ** 2)
            z = abs(anchor) / (0.032 + mad + disp * 0.5)
            match = 1 / (1 + (z / 1.5) ** 2)
            quality = 1 / (1 + (mad / 0.028) ** 2 + (disp / 0.064) ** 2)
            resolution = math.tanh(math.log(max(0.001, size / 0.20)))
            change = (
                2.1 * reliability * (0.55 * (match - 0.60) + 0.45 * (quality - 0.68))
            )
            change += 0.30 * (
                0.55 * (conf - 0.7) + 0.24 * resolution + 0.21 * (quality - 0.70)
            )
            if not group:
                change += 0.35 * resolution * conf
        bound = min(0.065, 0.19 * size)
        amount = bias + (max(-bound, min(bound, shift)))
        t = np.asarray(row["t"]) + math.expm1(amount) * ray
        score = row["score"] * math.exp(max(-1.7, min(1.7, change)))
        if t[2] <= 0:
            t = np.asarray(row["t"])
        result.append(dict(row, t=t.tolist(), score=score))
    return result, biases


@torch.inference_mode()
def refine(obs, rows, metric, trials):
    if len(obs.views) != 1 or obs.views[0].depth is not None:
        raise ValueError("Requires a single RGB view without measured depth")
    if not rows:
        return [], {}
    rendered = {
        o: calibration(trials.get(o, []))
        for o, (mesh, info) in obs.models.items()
        if mesh.visual.kind in ("vertex", "texture")
        and any(r["obj_id"] == o for r in rows)
    }
    z = metric.predict(obs.views[0])
    features = measurements(obs, rows, z)
    output, local = correct(rows, features, rendered)
    return output, dict(
        biases={
            "local": local,
            "observed": offsets(rows, rendered, "observed"),
            "supported": offsets(rows, rendered, "supported"),
        },
        anchors=sum(x[-3] > 0.025 for x in features),
        measurements=features,
        samples={k: data[1] for k, data in rendered.items() if data[1]},
    )
