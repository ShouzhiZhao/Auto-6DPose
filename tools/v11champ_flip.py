"""Challenge a pose with rotations around CAD axes, testing only observed differences.

The CAD frame supplies seeds, never extra equivalences at scoring time. All
lengths in this file are millimetres. No real pose labels or target counts.
"""

import itertools
from functools import lru_cache
from collections import defaultdict
import torch
import numpy as np
from pose6d import v11f_render as render
from . import v11v_tless_turn as turn, v11v_tless as geometry, v11champ_modes as modes


def seeds(vertices, sym):
    """Signed permutations in SO(3), modulo true CAD symmetry, preserving gross extents."""
    v = vertices.detach().cpu().numpy()
    extent = np.ptp(v, axis=0)
    S = sym[:, :3, :3].detach().cpu().numpy()
    keep = [np.eye(3)]
    for perm in itertools.permutations(range(3)):
        if np.max(np.abs(extent - extent[list(perm)])) > 0.14 * max(extent):
            continue
        for signs in itertools.product((-1, 1), repeat=3):
            A = np.eye(3)[list(perm)] * np.asarray(signs)[:, None]
            if np.linalg.det(A) < 0:
                continue
            if any(((A - B @ S) ** 2).sum((1, 2)).min() < 0.03 for B in keep):
                continue
            keep.append(A)
    # Axis reversals first, then quarter turns. Do not let an approximately
    # cubic box cause an unbounded number of low-probability tests.
    keep[1:] = sorted(keep[1:], key=lambda a: -np.abs(a.diagonal()).sum())[:7]
    return vertices.new_tensor(np.stack(keep))


@lru_cache(48)
def group(vertices, sym):
    return seeds(vertices, sym)


def test(cad, S, R, t, prior, rgb, z, K):
    P, F, c, _, _, _, d = cad
    A = group(P, S)
    n, m = len(R), len(A)
    if m == 1:
        return []
    center = R @ c + t
    mat, depth, gray, _, _, _ = modes._crops(z, rgb.mean(0), K, center, d)
    spin = R[:, None] @ A[None]
    shift = center[:, None] - spin @ c
    k = mat.repeat_interleave(m, 0)
    r = spin.flatten(0, 1)
    u = shift.flatten(0, 1)
    chunks = []
    batch = max(1, min(24, 2_000_000 // len(P)))
    for start in range(0, len(r), batch):
        s = slice(start, start + batch)
        chunks.append(
            render.raster(render.project(P, r[s], u[s], k[s]), F, modes.SIDE)[0]
        )
    maps = torch.cat(chunks).reshape(n, m, modes.SIDE, modes.SIDE)
    edges = geometry._sensor_edges(depth, gray)
    base = maps[:, 0:1].expand_as(maps[:, 1:]).flatten(0, 1)
    options = maps[:, 1:].flatten(0, 1)
    observed = depth.repeat_interleave(m - 1, 0)
    cue = edges.repeat_interleave(m - 1, 0)
    # Independent geometric evidence replaces a learned orientation prior
    # only if both common-depth and contour tests are compatible.
    g = turn._gain(
        base, options, observed, cue, torch.ones(len(options), device=P.device)
    )
    best, j = g.reshape(n, m - 1).max(1)
    i = torch.arange(n, device=P.device)
    good = (best > 0.09 + 0.11 * prior) & (shift[i, j + 1, 2] > 0)
    # Preserve a second, physically supported interpretation on close calls.
    sigma = (1.5 + 0.003 * observed).clamp(2.0, 6.0)
    a = turn._visible(base, observed, cue, sigma)
    b = turn._visible(options, observed, cue, sigma)
    diff = b["fit"] - a["fit"]
    rank = (
        diff
        + 0.30 * (b["precision"] - a["precision"])
        + (b["count"] - a["count"]) / (a["count"] + 100) * 0.15
    )
    same = (
        (b["coverage"] > 0.16)
        & (b["count"] >= 96)
        & (b["count"] > 0.84 * a["count"])
        & (b["fit"] > 0.34)
        & (b["free"] <= a["free"] + 0.02)
        & (b["free"] < 0.15)
    )
    support, idx = rank.masked_fill(~same, -torch.inf).reshape(n, m - 1).max(1)
    reserve = (support > -0.025) & ~good & (shift[i, idx + 1, 2] > 0)
    col = torch.where(good, j, idx) + 1
    return torch.cat(
        [good[:, None], reserve[:, None], spin[i, col].flatten(1), shift[i, col]], 1
    ).tolist()


@torch.inference_mode()
def apply(frame, db, poses):
    rgb, z, K = frame
    main = [dict(v) for v in poses]
    more = []
    summary = {"tried": 0, "changed": 0, "additional": 0}
    groups = defaultdict(list)
    for j in sorted(range(len(poses)), key=lambda i: -poses[i]["score"])[:32]:
        if poses[j]["score"] >= 0.035:
            groups[poses[j]["obj_id"]].append(j)
    for oid, ids in groups.items():
        cad, S, _ = db.cad(oid)
        x = K.new_tensor(
            [[*poses[j]["R"], *poses[j]["t"], poses[j]["score"]] for j in ids]
        )
        for a in range(0, len(x), 8):
            t = x[a : a + 8]
            result = test(
                cad,
                S,
                t[:, :9].view(-1, 3, 3),
                t[:, 9:12],
                t[:, 12],
                rgb[0],
                z[0, 0],
                K,
            )
            summary["tried"] += len(result)
            for j, v in zip(ids[a : a + 8], result):
                if not v[0] and not v[1]:
                    continue
                p = poses[j]
                proposal = dict(p, R=v[2:11], t=v[11:])
                if v[0]:
                    main[j] = proposal
                    summary["changed"] += 1
                    more.append(dict(p, score=0.18 * p["score"]))
                elif v[1]:
                    more.append(dict(proposal, score=0.12 * p["score"]))
    summary["additional"] = len(more)
    return main, main + more, summary
