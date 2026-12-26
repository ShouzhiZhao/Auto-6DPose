"""Multi-view matching for one physical instance in a calibrated rig.

A single bank owns all parameters. Camera tensors have leading V here, the
caller supplies a batch of one. Coordinates are crop pixel centres, optical
depths and positions are metres.
"""

import torch
from torch.nn import functional as F


def _sample(feat, uv, h, w):
    """Bilinear sampling on a feature lattice with half-cell image boundaries."""
    grid = (uv.float() + 0.5) * uv.new_tensor([2 / w, 2 / h]) - 1
    z = F.grid_sample(
        feat.float(),
        grid.reshape(len(feat), -1, 1, 2),
        padding_mode="border",
        align_corners=False,
    )
    return (
        z.squeeze(-1)
        .transpose(1, 2)
        .reshape(*uv.shape[:-1], feat.size(1))
        .to(feat.dtype)
    )


def _avg(x, weight, dim, keepdim=False):
    return (x * weight).sum(dim, keepdim=keepdim) / weight.sum(
        dim, keepdim=keepdim
    ).clamp_min(1)


def _padding(live):
    # All-masked attention can produce NaNs. Such outputs are always discarded.
    mask = ~live
    mask[..., 0] &= live.any(-1)
    return mask


@torch.no_grad()
def _orders(pos, normal):
    """Overlapping neighbourhoods via two spatial orders and a normal-aware order."""
    xyz = ((pos + 1).clamp(0, 2) * 511).long()
    bit = torch.arange(10, device=pos.device)
    morton = (((xyz[..., None] >> bit) & 1) << (3 * bit)).sum(-1)
    x, y, z = morton.unbind(-1)
    octant = ((normal > 0).long() * xyz.new_tensor([1, 2, 4])).sum(-1)
    return [
        (x + 2 * y + 4 * z).argsort(),
        (z + 2 * x + 4 * y).argsort().roll(16),
        (4 * x + 2 * z + y + (octant << 30)).argsort(),
    ]


def _sparse(layer, token, order):
    # The full 4096-point cloud never materializes a dense attention map.
    b, n, d = token.shape
    grouped = token[:, order].reshape(-1, 32, d)
    return layer(grouped).reshape(b, n, d)[:, order.argsort()]


def _templates(visual, surface, t, normals):
    rgb, uv, visible = t["rgb"], t["uv"], t["visible"]
    if rgb.ndim == 5:
        rgb, uv, visible = rgb[0], uv[0], visible[0]
    h, w = rgb.shape[-2:]
    # Projection and bilinear sampling commute. Project on the small DINO grid.
    tap = torch.cat(visual(rgb), 1).permute(0, 2, 3, 1)
    grid = surface["template"](tap).permute(0, 3, 1, 2)
    live = visible.bool() & uv.isfinite().all(-1)
    sample = _sample(grid, uv.masked_fill(~live[..., None], 0), h, w)
    # Surface normals in the template cameras make front-facing and grazing
    # evidence distinguishable even on an untextured model.
    with torch.autocast(normals.device.type, enabled=False):
        angle = normals @ t["R"].float().reshape(len(rgb), 3, 3).mT
    gate = surface["normal_vis"](
        torch.cat([sample, angle.to(sample.dtype)], -1)
    ).sigmoid()
    # Retain the absolute gate (including for a single supporting template).
    pooled = _avg(sample * gate, live[..., None], 0, True)
    return pooled, live.float().mean(0)


def _surface(bank, data, p, n, rgb, rgb_valid):
    m = bank["surface"]
    with torch.no_grad(), torch.autocast(p.device.type, enabled=False):
        ids = torch.cdist(p, p).topk(17, largest=False).indices[:, 1:]
        delta = p[ids] - p[:, None]
        length = delta.norm(dim=-1, keepdim=True)
        offset = F.normalize(delta, dim=-1, eps=1e-6)
        nn = n[ids]
        edge = torch.cat(
            [
                delta,
                nn - n[:, None],
                length,
                (n[:, None] * nn).sum(-1, True),
                (n[:, None] * offset).sum(-1, True),
                (nn * offset).sum(-1, True),
            ],
            -1,
        )
        orders = _orders(p, n)
    descriptor = m["edge"](edge)
    color = torch.where(rgb_valid.bool(), 2 * rgb.float() - 1, 0.0)
    z = torch.cat(
        [descriptor.mean(1), descriptor.amax(1), p, n, color, rgb_valid.float()], -1
    )
    z = m["point"](z)[None]
    for i, block in enumerate(m["shape"]):
        z = _sparse(block, z, orders[i % 3])
    appearance, frac = _templates(bank["visual"], m, data, n)
    z = z + appearance
    for i, block in enumerate(m["appearance"]):
        z = _sparse(block, z, orders[i])
    return z[0], frac


def _image(bank, rgb, mask, K, d, depth, points, normals):
    m = bank["image"]
    v = len(rgb)
    mono = m["mono"](
        dict(
            rgb=rgb,
            mask=mask,
            K=K,
            diameter=d.expand(v),
            points=points[None, ::2].expand(v, -1, -1),
            normals=normals[None, ::2].expand(v, -1, -1),
        )
    )
    photo = rgb * (0.2 + 0.8 * mask) + 0.45 * 0.8 * (1 - mask)
    taps = bank["visual"](photo)
    maps = m["pyramid"](rgb, mask, K, d.expand(v), taps, depth)
    coarse = m["p16"](maps["p16"].flatten(2).transpose(1, 2))
    for block in m["context"]:
        coarse = block(coarse)
    h, w = maps["p16"].shape[-2:]
    up = F.interpolate(
        coarse.mT.reshape(v, -1, h, w),
        scale_factor=2,
        mode="bilinear",
        align_corners=False,
    )
    pixel = m["p8_in"](maps["p8"].flatten(2).transpose(1, 2)) + up.flatten(2).transpose(
        1, 2
    )
    return maps, pixel, mono


def _window(block, z, h, w, shift):
    v, _, d = z.shape
    unit = 8
    top = 4 if shift else 0
    pad_w, pad_h = (-(w + top)) % unit, (-(h + top)) % unit
    hh, ww = top + h + pad_h, top + w + pad_w
    frame = F.pad(z.reshape(v, h, w, d), (0, 0, top, pad_w, top, pad_h))
    parts = frame.reshape(v, hh // unit, unit, ww // unit, unit, d).transpose(2, 3)
    ctx = block(parts.reshape(-1, unit * unit, d)).reshape_as(parts)
    out = ctx.transpose(2, 3).reshape(v, hh, ww, d)
    return out[:, top : top + h, top : top + w].reshape_as(z)


def _exchange(m, i, image, anchor, live, order, h, w):
    from_image = m["image_to_surface"][i](anchor, image, _padding(live))
    from_surface = m["surface_to_image"][i](image, anchor)
    # Estimate a pair of gates for each anchor with its own attended image context.
    gate = m["bidirectional_gate"](torch.cat([anchor, from_image], -1)).sigmoid()
    surface = anchor + gate[..., :1] * (from_image - anchor)
    pixels = image + gate[..., 1:].mean(1, True) * (from_surface - image)
    return (
        _window(m["image_window"][i], pixels, h, w, i % 2),
        _sparse(m["surface_self"][i], surface, order),
    )


def _correspond(bank, maps, image, surface, mask, orders):
    anchor = surface[None, :512].expand(len(image), -1, -1)
    live = F.max_pool2d(mask, 8, 8).flatten(1) > 0.5
    h, w = maps["p8"].shape[-2:]
    for i in range(4):
        image, anchor = _exchange(
            bank["correspondence"],
            i,
            image,
            anchor,
            live,
            orders[i % 3],
            h,
            w,
        )
    update = bank["image"]["p8_out"](image)
    maps["p8"] = maps["p8"] + update.mT.reshape_as(maps["p8"])
    peaks = bank["local"]["search"](anchor, maps["p8"], maps["p4"], maps["p2"], mask)
    return anchor, peaks


def _gather(map_, idx):
    return map_.flatten(1).gather(1, idx.flatten(1)).reshape_as(idx)


def _sensor(uv, valid, depth, mono, Kinv, T):
    v = len(uv)
    pix = uv.round().long()
    idx = pix[..., 1] * depth.size(-1) + pix[..., 0]
    z = _gather(depth, idx)
    measured = (z > 0.02) & torch.isfinite(z) & valid
    prior = _gather(mono["depth"], idx)
    confidence = torch.where(measured, 1.0, _gather(mono["confidence"], idx)) * valid
    depth = torch.where(measured, z, prior).masked_fill(~valid, 0)
    local = F.pad(uv.reshape(v, -1, 2), (0, 1), value=1) @ Kinv.mT
    lift = (local @ T[:, :3, :3].mT).reshape(*uv.shape[:-1], 3)
    origins = T[:, :3, 3]
    return dict(
        origins=origins,
        rays=F.normalize(lift, dim=-1),
        lift=lift,
        measured=measured,
        depth=depth,
        confidence=confidence,
        observed=origins[:, None, None] + lift * depth[..., None],
    )


def _attributes(peaks, sensor, p, n, frac, d, h, w):
    uv, cov = peaks["uv"], peaks["cov"]
    shape = uv.shape[:-1]
    indices = (
        ((uv.new_tensor([1, w // 8]) * (peaks["uv32"] - 3.5) / 8).sum(-1))
        .round()
        .long()
    )
    indices = indices.masked_fill(~peaks["valid32"], 0)
    retained = peaks["logp_p8"].gather(-1, indices).exp() * peaks["valid32"]
    missed = (peaks["visibility"] - retained.sum(-1)).clamp(0, 1)
    z = sensor["depth"] / d
    # 2+3+3+3+3+3+3+2+2+3+3+2 = 32 native, geometric and reliability features.
    inputs = [
        (uv + 0.5) * uv.new_tensor([2 / w, 2 / h]) - 1,
        cov.flatten(-2)[..., (0, 1, 3)],
        sensor["rays"],
        (sensor["origins"] / d).asinh()[:, None, None].expand(*shape, 3),
        (sensor["observed"] / d).asinh(),
        p[None, :, None].expand(*shape, 3),
        n[None, :, None].expand(*shape, 3),
        uv - uv.round(),
        (uv - peaks["uv8"]) / 4,
        torch.stack((z.asinh(), sensor["measured"].float(), sensor["confidence"]), -1),
        torch.stack((peaks["visibility"], missed, frac[None].expand_as(missed)), -1)
        .unsqueeze(2)
        .expand(*shape, 3),
        torch.stack((peaks["score8"].clamp(-24, 24), peaks["score"].clamp(-24, 24)), -1)
        / 12,
    ]
    return torch.cat(inputs, -1), missed


def _correct(peaks, params):
    valid = peaks["valid"]
    u0, cov = peaks["uv"], peaks["cov"]
    # Keep the winner's native pixel including at a one-pixel mask boundary.
    shift = (0.499 - (u0 - u0.round()).abs()).clamp_min(0) * params[..., :2].tanh()
    uv = (u0 + shift).masked_fill(~valid[..., None], 0)
    a, b, c = params[..., 2:5].tanh().unbind(-1)
    L = torch.stack([1 + 0.55 * a, a * 0, 0.35 * b, 1 + 0.55 * c], -1).unflatten(
        -1, (2, 2)
    )
    eye = torch.eye(2, device=uv.device)
    cov = L @ (cov - 0.04 * eye) @ L.mT + 0.0625 * eye
    return uv, cov


def _describe(m, maps, uv, live, attr, anchor):
    v, a, k = live.shape
    h, w = 2 * maps["p2"].size(-2), 2 * maps["p2"].size(-1)
    local = [_sample(maps[name], uv, h, w) for name in ("p4", "p2", "p8")]
    peak = m["patch"](torch.cat([*local, attr.to(local[0].dtype)], -1)).reshape(
        v * a, k, -1
    )
    padding = _padding(live.reshape(v * a, k))
    for block in m["peak_attention"]:
        peak = block(peak, padding=padding)
    expanded = m["reduce"](peak) * live.reshape(v * a, k, 1)
    token = anchor.reshape(v * a, 1, -1)
    for block in m["local_read"]:
        token = block(token, expanded, padding)
    return (
        token.reshape(v, a, -1),
        peak.reshape(v, a, k, -1),
        expanded.reshape(v, a, k, -1),
    )


def _local(m, maps, peaks, attr, anchor, orders):
    # Peak attention and reads use independent sets of eight alternatives per anchor.
    token, peak, expanded = _describe(m, maps, peaks["uv"], peaks["valid"], attr, anchor)
    for i, layer in enumerate(m["surface_context"]):
        token = _sparse(layer, token, orders[i % 3])
    params = m["offset_and_covariance"](
        torch.cat([token[:, :, None].expand_as(expanded), peak], -1),
    ).float()
    return token[:, :, None] + expanded, params


def _nodes(x):
    return x.transpose(0, 1).flatten(1, 2)


@torch.no_grad()
def _edges(sensor, uv, valid, T, K, d):
    """Conditional stereo and depth evidence, indexed [anchor, source, destination].

    Depth-free pairs require enough parallax for positive triangulation. A
    measured source instead supplies its own point. The discrepancy in the
    second image has different costs in free space and behind an occluder.
    """
    v, a, k = valid.shape
    n = v * k
    rays, origins = _nodes(sensor["rays"]), sensor["origins"]
    measured = _nodes(sensor["measured"])
    live = _nodes(valid)
    active = valid.flatten(1).any(1)
    baseline = torch.cdist(origins, origins)
    repeated = baseline <= torch.maximum(d * 0.002, d.new_tensor(1e-4))
    scale = 1.0 / (repeated & active[None]).sum(-1).float().clamp_min(1)
    camera = torch.arange(v, device=d.device).repeat_interleave(k)
    bias = scale.log()[camera].view(1, 1, n).expand(a, n, n)
    extra = torch.zeros((a, n, 8), device=d.device)
    if v > 1:
        center = origins[camera]
        delta = center[None] - center[:, None]
        c = (rays @ rays.mT).clamp(-1, 1)
        sin2 = (1 - c.square()).clamp_min(0)
        rhs = (rays[:, :, None] * delta).sum(-1)
        sa = (rhs + c * rhs.mT) / sin2.clamp_min(1e-6)
        triangulated = (sin2 > 1e-5) & (sa > 0.01) & (sa.mT > 0.01)
        independent = (
            (~repeated[camera[:, None], camera[None]])
            & live[:, None]
            & live[:, :, None]
        )
        support = independent & (triangulated | measured[:, :, None])
        source = torch.where(
            measured[:, :, None, None],
            _nodes(sensor["observed"])[:, :, None],
            center[None, :, None] + rays[:, :, None] * sa[..., None],
        )
        matrix = (K @ T[:, :3, :3].mT)[camera]
        pixel = torch.einsum("aijc,jdc->aijd", source - center, matrix)
        z = pixel[..., 2]
        support &= z > 0.01
        error = (
            pixel[..., :2] / z.clamp_min(0.01)[..., None] - _nodes(uv)[:, None]
        ).norm(dim=-1)
        offset = (z - _nodes(sensor["depth"])[:, None]) / (0.025 * d + 0.001)
        offset = offset.masked_fill(~measured[:, None], 0)
        occluded = offset > 1
        free = offset < -1
        cost = torch.log1p((error / 3).square())
        cost += torch.where(occluded, 0.25, 1.0) * torch.log1p(offset.square())
        # Neutral within-camera edges. A weak pair does not erase local evidence.
        geometric = (1.5 - cost).clamp(-6, 1.5).masked_fill(~support, 0)
        bias = bias + geometric
        strength = cost.neg().exp() * support
        weight = strength / strength.sum(-1, True).clamp_min(1)
        by_camera = strength.unflatten(-1, (v, k)).amax(-1)
        extra = torch.stack(
            [
                strength.amax(-1),
                (by_camera * scale).sum(-1) / (active * scale).sum().clamp_min(1),
                (weight * sin2.sqrt()).sum(-1),
                (weight * measured[:, None]).sum(-1),
                (weight * free).sum(-1),
                (weight * occluded).sum(-1),
                (weight * (error / 8).clamp_max(1)).sum(-1),
                (weight * (offset / 5).clamp(-1, 1)).sum(-1),
            ],
            -1,
        )
    return bias.masked_fill(~live[:, None], -1e4), extra, scale


def _rays(block, x, bias):
    # A single additive edge tensor is broadcast over heads. nn.MultiheadAttention
    # would require materialising twelve copies of the per-anchor graph.
    attn = block.attention
    qkv = F.linear(block.norm(x), attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = (
        z.unflatten(-1, (attn.num_heads, 64)).transpose(1, 2) for z in qkv.chunk(3, -1)
    )
    z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None])
    x = x + attn.out_proj(z.transpose(1, 2).flatten(2))
    return x + block.ff(x)


def _rig(m, token, attr, live, orders, edges, extra, scale):
    v, a, k = live.shape
    z = _nodes(token) + m["pair"](torch.cat([_nodes(attr[..., :24]), extra], -1))
    for layer in m["ray_attention"]:
        z = _rays(layer, z, edges)
    z = z.unflatten(1, (v, k)).transpose(0, 1)
    weight = (live.float() * scale[:, None, None])[..., None].to(z.dtype)
    summary = _avg(z, weight, (0, 2))[None]
    for i, layer in enumerate(m["surface_graph"]):
        summary = _sparse(layer, summary, orders[i % 3])
    result = z + summary[:, :, None]
    pooled = _avg(result, live[..., None], (1, 2))
    camera = m["camera_weight"](pooled).squeeze(-1).float()
    logits = m["inlier"](result).float()
    return result, camera, logits


def match(bank, x):
    """One CAD request. Return [V,512,8,...] correspondences and features.

    Template dicts hold RGB [T,3,H,W], object-to-camera R [T,3,3], projection uv
    [T,4096,2] and z-buffer visibility [T,4096]. Camera logits are trained separately from match
    logits. The geometric backend uses camera_weight once per supporting view.
    """
    if x["rgb"].ndim != 5 or x["rgb"].size(0) != 1 or x["points"].shape != (1, 4096, 3):
        raise ValueError("Expected one multi-camera request and 4096 surface samples")
    rgb = x["rgb"][0].float()
    v, _, h, w = rgb.shape
    K, T = x["K"][0].float(), x["view_to_ref"][0].float()
    mask = x["mask"][0] > 0.5
    if "view_valid" in x:
        mask &= x["view_valid"].bool().reshape(v, 1, 1, 1)
    if "pixel_valid" in x:
        mask &= x["pixel_valid"][0].bool()
    depth = (
        x["depth"][0].float()
        if "depth" in x
        else torch.zeros_like(mask, dtype=torch.float)
    )
    d = x["diameter"].float().reshape(()).clamp_min(1e-6)
    pts, normals = x["points"][0].float(), F.normalize(x["normals"][0].float(), dim=-1)
    p = (pts - pts.mean(0)) / d
    orders = _orders(p[:512], normals[:512])
    surface, frac = _surface(
        bank, x["templates"], p, normals, x["point_rgb"][0], x["rgb_valid"][0]
    )
    maps, image, mono = _image(bank, rgb, mask.float(), K, d, depth, pts, normals)
    anchor, peaks = _correspond(bank, maps, image, surface, mask.float(), orders)
    live = peaks["valid"]
    with torch.autocast(rgb.device.type, enabled=False):
        Kinv = torch.linalg.inv(K)
        sensor = _sensor(peaks["uv"], live, depth, mono, Kinv, T)
        attr, missed = _attributes(
            peaks, sensor, p[:512], normals[:512], frac[:512], d, h, w
        )
    token, params = _local(bank["local"], maps, peaks, attr, anchor, orders)
    with torch.autocast(rgb.device.type, enabled=False):
        uv, cov = _correct(peaks, params)
        sensor = _sensor(uv, live, depth, mono, Kinv, T)
        edges, extra, scale = _edges(sensor, uv, live, T, K, d)
    token, camera, inlier = _rig(
        bank["multiview"], token, attr, live, orders, edges, extra, scale
    )
    with torch.autocast(rgb.device.type, enabled=False):
        # Local alternatives share the total evidence of a single anchor.
        raw = peaks["score"] + params[..., 5] + inlier[..., 0]
        conditional = raw.masked_fill(~live, -1e4).log_softmax(-1)
        visibility = peaks["visibility_logit"] + _avg(inlier[..., 1], live, -1)
        logit = (conditional + visibility[..., None]).masked_fill(~live, -1e4)
        # Zero logit is the reference event for an unmatched anchor.
        out = dict(
            **maps,
            **sensor,
            uv=uv,
            cov=cov,
            valid=live,
            logit=logit,
            null_logit=torch.zeros_like(visibility),
            token=token * live[..., None],
            camera_weight=camera.sigmoid() * scale * live.flatten(1).any(1),
            camera_logit=camera,
            surface=surface,
            mono=mono,
            peaks=peaks,
            missed_mass=missed,
            visibility_logit=visibility,
            inlier_logit=inlier[..., 0],
        )
        return out
