"""Registered metric depth correction of calibrated multi-camera RGB hypotheses.

All coordinates are in millimetres.  The robust projective point-to-plane
system is formed in the reference camera, with normalized per-view evidence.
No dataset, object identity or other frames are used to choose parameters.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pose6d.v11f_render import raster, project
from .edges import _increment

SIDE = 160


def bank_for(meshes, device):
    bank = {}
    for oid, (mesh, info) in meshes.items():
        xyz = torch.tensor(
            np.asarray(mesh.vertices), device=device, dtype=torch.float32
        )
        tri = torch.tensor(np.asarray(mesh.faces), device=device, dtype=torch.int32)
        fn = torch.tensor(
            np.asarray(mesh.face_normals), device=device, dtype=torch.float32
        )
        center = (xyz.amin(0) + xyz.amax(0)) * 0.5
        bank[oid] = (xyz, tri, fn, center, float(info["diameter"]))
    return bank


def solve(J, b, w):
    eye = torch.eye(6, device=J.device)
    # A view with very few inliers may contribute but never dominate.
    wt = w / w.sum(-1, keepdim=True).clamp_min(160)
    left = J.mT * wt[..., None, :]
    H = (left @ J).sum(1)
    g = (left @ b[..., None]).sum(1)
    damp = 0.0015 + 0.004 * H.diagonal(dim1=-2, dim2=-1).mean(1)
    return torch.linalg.solve_ex(H + eye * damp[:, None, None], g)[0].squeeze(-1)


@torch.inference_mode()
def refine(views, rows, bank, device="cuda:0"):
    if not rows:
        return []
    N, V = len(rows), len(views)
    assert V > 0
    labels = [r["oid"] for r in rows]
    ids = {k: [i for i, v in enumerate(labels) if v == k] for k in sorted(set(labels))}
    R = torch.tensor(
        [r["R"] for r in rows], device=device, dtype=torch.float32
    ).reshape(-1, 3, 3)
    t = R.new_tensor([r["t"] for r in rows])
    a = torch.stack([bank[k][3] for k in labels])
    diam = R.new_tensor([bank[k][4] for k in labels])
    C = t + (R @ a[..., None]).squeeze(-1)
    T = R.new_tensor(np.stack([v[1] for v in views]))
    E = T[:, :3, :3]
    B = T[:, :3, 3]
    K = R.new_tensor(np.stack([v[0] for v in views]))
    local = (E.mT[None] @ (C[:, None] - B)[..., None]).squeeze(-1)
    uv = (K[None] @ local[..., None]).squeeze(-1)
    mid = uv[..., :2] / uv[..., 2:].clamp_min(1)
    span = (1.34 * K[:, 0, 0] * diam[:, None] / local[:, :, 2].clamp_min(1)).clamp_min(
        20
    )
    kc = K[None].expand(N, -1, -1, -1).clone()
    kc[:, :, :2, :] *= (SIDE / span)[..., None, None]
    kc[:, :, :2, 2] += (SIDE - 1) * 0.5 - mid * (SIDE / span)[..., None]
    axis = torch.arange(SIDE, device=device)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).float()
    rays = (
        torch.cat((grid, torch.ones_like(grid[..., :1])), dim=-1).view(1, 1, -1, 3)
        @ torch.linalg.inv_ex(kc)[0].mT
    )
    ref_ray = rays @ E.mT
    observed = []
    for j, (_, _, depth) in enumerate(views):
        h, w = depth.shape
        native = (
            mid[:, j, None, None]
            + ((grid - (SIDE - 1) * 0.5) / SIDE) * span[:, j, None, None, None]
        )
        sampling = (native + 0.5) * R.new_tensor([2 / w, 2 / h]) - 1
        value = F.grid_sample(
            depth[None, None],
            sampling.reshape(1, N * SIDE, SIDE, 2),
            mode="nearest",
            align_corners=False,
        )
        observed.append(value.reshape(N, -1))
    obs = torch.stack(observed, 1)
    # Quantization and increasing uncertainty with standoff distance.
    sigma = (0.35 + 0.00048 * local[..., 2]).clamp(0.55, 2.5)
    safe = local[..., 2] > diam[:, None]
    radius = diam * 0.5

    def measure(rot, center, update):
        shift = center - (rot @ a[..., None]).squeeze(-1)
        rv = E.mT[None] @ rot[:, None]
        tv = (E.mT[None] @ (shift[:, None] - B)[..., None]).squeeze(-1)
        z = R.new_empty(N, V, SIDE * SIDE)
        if update:
            norm = R.new_empty(N, V, SIDE * SIDE, 3)
        for oid, ix in ids.items():
            xyz, tri, fn = bank[oid][:3]
            p = project(
                xyz, rv[ix].flatten(0, 1), tv[ix].flatten(0, 1), kc[ix].flatten(0, 1)
            )
            zz, fid = raster(p, tri, SIDE)
            z[ix] = zz.reshape(-1, V, SIDE * SIDE)
            if update:
                normals = fn[fid.clamp_min(0).long()].reshape(
                    len(ix), V, SIDE * SIDE, 3
                )
                norm[ix] = normals @ rot[ix, None].mT
        residual = obs - z
        surface = (z > 0) & safe[..., None]
        valid = surface & (obs > 0)
        delta = residual / sigma[..., None]
        visible = valid & (delta >= -3.0)

        def total(v):
            return v.sum(-1).float()

        size = total(surface).clamp_min(64)
        count = total(visible)
        seen = (count / size).clamp(0, 1)
        denom = count.clamp_min(100)
        mass = total(visible / (1 + (delta / 1.7).square())) / denom
        free = total(visible * ((delta - 1.5) / 4.0).clamp(0, 1)) / denom
        trust = (seen / 0.27).clamp(0, 1) * (count / 220).clamp(0, 1)
        utility = (mass - 0.7 * free + 0.26 * seen - 0.35) * trust
        if not update:
            return utility, trust
        cosine = (ref_ray * norm).sum(-1)
        w = (
            valid
            * (cosine.abs() > 0.24)
            * (delta.abs() < 6)
            / (1 + (delta / 2.35).square())
        )
        w *= trust[..., None]
        xyz = z[..., None] * ref_ray + B[:, None]
        radial = (xyz - center[:, None, None]) / radius[:, None, None, None]
        J = torch.cat((torch.linalg.cross(radial, norm), norm), -1)
        x = solve(J, residual * cosine, w)
        spin = x[:, :3] / radius[:, None]
        dp = x[:, 3:]
        da = spin.norm(dim=-1) / 0.028
        dt = dp.norm(dim=-1) / (0.014 * diam).clamp(0.65, 2.5)
        rate = 0.8 / torch.maximum(da, dt).clamp_min(1.0)[:, None]
        return utility, trust, _increment(spin * rate) @ rot, center + dp * rate

    u0, s0, r1, c1 = measure(R, C, True)
    u1, s1, r2, c2 = measure(r1, c1, True)
    u2, s2 = measure(r2, c2, False)
    u = torch.stack([u0, u1, u2], 1)
    trust = torch.stack([s0, s1, s2], 1)
    gain = (u - u[:, :1]).sum(-1) / s0.sum(-1).clamp_min(1)[:, None]
    # A conflicting view vetoes motion. Reject improvements obtained by
    # hiding a well-observed surface, or by drifting into an empty area.
    safe_move = ((u - u[:, :1]).amin(-1) > -0.055) & (
        (trust + 0.15 >= trust[:, :1]).all(-1)
    )
    admissible = (
        (gain > 0.008) & safe_move & (u.sum(-1) > 0) & (s0.sum(-1)[:, None] > 0.44)
    )
    pick = torch.where(admissible, gain, 0.0).argmax(-1)
    ids_n = torch.arange(N, device=device)
    rn = torch.stack([R, r1, r2], 1)[ids_n, pick]
    cn = torch.stack([C, c1, c2], 1)[ids_n, pick]
    tn = cn - (rn @ a[..., None]).squeeze(-1)
    kept = u[ids_n, pick]
    live = trust[ids_n, pick]
    evidence = (kept - 0.13 * live).sum(-1) / live.sum(-1).clamp_min(1)
    packed = (
        torch.cat(
            (
                pick[:, None],
                rn.flatten(1),
                tn,
                evidence[:, None],
                gain[ids_n, pick, None],
                live.sum(-1)[:, None],
            ),
            1,
        )
        .cpu()
        .tolist()
    )
    result = []
    for original, item in zip(rows, packed):
        step = int(item[0])
        corrected = dict(original)
        if step:
            corrected.update(R=item[1:10], t=item[10:13])
        corrected.update(step=step, evidence=item[13], gain=item[14], live=item[15])
        result.append(corrected)
    return result
