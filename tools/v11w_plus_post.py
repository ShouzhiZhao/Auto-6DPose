"""Inference-only extract. See PIPELINE.md for input conventions."""
from __future__ import annotations
from collections import defaultdict
from functools import partial
import math
import numpy as np
import torch
from . import v11w_post as base, v11w_verify as verifier
from .v11_state import require
from .v11f_roles_model import _local

SOURCES = (*base.SOURCES, "muse", "nids")


EXTRA_HYPOTHESES = 2


MAX_ROWS = 80


MIN_ANGLE = math.cos(math.radians(15))


def novel(R, t, center, diameter, q, valid, selected, reference, eligible, meta, peers):
    """Select two competitive new basins under annotated object symmetry."""
    p = t + R @ center
    offset = (p - p[selected]).norm(dim=-1) / diameter
    alive = valid & (offset < 0.16) & (q > 0.08) & (q > 0.55 * q[selected])
    alive &= (
        q.isfinite() & t.isfinite().all(1) & (t[:, 2] > 0) & R.isfinite().all((1, 2))
    )

    def different(r):
        return verifier._equivalence(R, r, meta) < MIN_ANGLE

    for i in range(len(reference)):
        alive &= ~eligible[i] | different(reference[i])
    utility = q / (1 + (offset / 0.12).square())
    corroboration = torch.zeros_like(q)
    for peer_r, peer_t in peers:
        # Distinguish orientation disagreements from two actual neighbours.
        peer_center = peer_t + peer_r @ center
        gap = (p - peer_center).norm(dim=-1) / diameter
        close = (p[selected] - peer_center).norm() < 0.12 * diameter
        cosine = verifier._equivalence(R, peer_r, meta).clamp(-1, 1)
        vote = (close & (gap < 0.065)) * torch.exp(
            -0.5 * (gap / 0.045).square() - 24 * (1 - cosine)
        )
        corroboration = torch.maximum(corroboration, vote)
    # Reserve a slot for independent support when it exists. The second
    # candidate always uses the original network quality at that location.
    priority = utility * (1 + 2 * corroboration)
    indices = []
    active = []
    for index in range(EXTRA_HYPOTHESES):
        score = priority if index == 0 else utility
        best = score.masked_fill(~alive, -torch.inf).argmax()
        active.append(alive.any())
        best = torch.where(active[-1], best, selected)
        indices.append(best)
        alive &= different(R[best])
    return torch.stack(indices), torch.stack(active)


def choices(cad, R, t, q, valid, selected, icp, meta, *, peers):
    ids, rots, positions, keep, local = verifier._choices(
        cad, R, t, q, valid, selected, icp, meta
    )
    extra, live = novel(
        R, t, cad[2], cad[-1], q, valid, selected, rots, keep, meta, peers
    )

    def before_fit(src, more):
        return torch.cat((src[:-1], more, src[-1:]))

    return (
        before_fit(ids, extra),
        before_fit(rots, R[extra]),
        before_fit(positions, t[extra]),
        before_fit(keep, live),
        local,
    )


def verify(cad, frame, mask, R, t, q, v, slot, icp, meta, peers):
    # The original geometry gate, depth measurement, colour checks, and
    # fallback behaviour are shared. The ICP proposal remains last.
    choose = partial(choices, peers=peers)
    geom = _local(verifier._geometry, _choices=choose)
    screen = _local(verifier._verify, _geometry=geom)
    return screen(cad, frame, mask, R, t, q, v, slot, icp, meta)


def source_peers(rows, ids, R, t, j):
    """Index correspondences only inside the same image, cluster and CAD."""
    groups = defaultdict(list)
    for k, i in enumerate(ids):
        r = rows[i]
        groups[r["scene"], r["image"], r["oid"], r["cluster"]].append(k)
    out = [[] for _ in ids]
    for members in groups.values():
        for k in members:
            for l in members:
                if rows[ids[k]]["src"] != rows[ids[l]]["src"]:
                    out[k].append((R[l, j[l]], t[l, j[l]]))
    return out


fuse = _local(base.fuse, SOURCES=SOURCES)


finish = _local(base.finalize, fuse=fuse)


def solve_frame(assets, key, rows, pred, dev):
    frame = assets.frame(*key)
    z = frame[1][0, 0]
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        selected = int(pred["selected_mode"][i])
        if selected < 0:
            require(not pred["mode_valid"][i].any(), "Invalid mode")
            continue
        require(selected < 128 and pred["mode_valid"][i, selected], "Bad selected slot")
        grouped[row["oid"]].append(i)
    result = defaultdict(list)
    for oid, ids in grouped.items():
        cad, _, surface = assets.cad(oid)
        info = assets.info[str(oid)]
        masks = [base.bitmap(rows[i]["seg"], dev) for i in ids]
        require(all(m.shape == z.shape for m in masks), "Wrong sensor shape")

        def column(k):
            return torch.as_tensor(pred[k][ids], device=dev)

        R, t, q, valid, selected = map(
            column, ("mode_R", "mode_t", "mode_probs", "mode_valid", "selected_mode")
        )
        R = R.float()
        mm = t.float() * 1000
        peers = source_peers(rows, ids, R, mm, selected)
        for first in range(0, len(ids), 24):
            sl = slice(first, first + 24)
            points = [base.cloud(m, z, frame[2]) for m in masks[sl]]
            fitted = surface.refine(
                points, R[sl], t[sl], q[sl], valid[sl], selected[sl]
            )
            for k, i in enumerate(ids[sl]):
                a = first + k
                icp = (
                    fitted["R"][k].float(),
                    fitted["t"][k].float() * 1000,
                    fitted["quality"][k].float(),
                    fitted["support"][k].float(),
                    fitted["slot"][k],
                )
                r = verify(
                    cad,
                    frame,
                    masks[a],
                    R[a],
                    mm[a],
                    q[a],
                    valid[a],
                    selected[a],
                    icp,
                    info,
                    peers[a],
                )
                result[oid].append(
                    dict(
                        R=r["R"],
                        t=r["t"],
                        q=r["q"],
                        depth=r["depth"],
                        mask=masks[a],
                        src=rows[i]["src"],
                        prior=rows[i]["unified_prior"],
                    )
                )
    return finish(key, frame, result, assets)


@torch.inference_mode()
def refine(ds, rows, predictions, dev):
    dev = torch.device(dev)
    require(
        dev.type == "cuda"
        and rows
        and np.array_equal(predictions["idx"], [r["id"] for r in rows]),
        "Expected aligned CUDA input",
    )
    n = len(rows)
    require(
        predictions["mode_R"].shape == (n, 128, 3, 3)
        and predictions["mode_t"].shape == (n, 128, 3)
        and predictions["mode_valid"].shape
        == predictions["mode_probs"].shape
        == (n, 128)
        and predictions["selected_mode"].shape == (n,),
        "Expected signed 128-slot predictions",
    )
    frames = defaultdict(list)
    for i, r in enumerate(rows):
        require(
            r["src"] in SOURCES and 0 <= r["unified_prior"] <= 1, "Unexpected detection"
        )
        frames[r["scene"], r["image"]].append(i)
    assets = base.open_inputs(ds, dev)
    out = []
    with torch.autocast("cuda", enabled=False):
        for key, indices in frames.items():
            require(len(indices) <= MAX_ROWS, "Budget overrun")
            data = {
                k: v[indices]
                for k, v in predictions.items()
                if k
                in {"mode_R", "mode_t", "mode_probs", "selected_mode", "mode_valid"}
            }
            out.extend(solve_frame(assets, key, [rows[i] for i in indices], data, dev))
    return out
