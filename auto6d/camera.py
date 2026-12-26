"""Calibrated RGB(D) test-time augmentation and projection. Pose lengths in metres."""

from __future__ import annotations
import torch
from tools.validation import require


def check(x):
    n = x["rgb"].shape[1]
    require(
        x["rgb"].shape[:3] == (1, n, 3)
        and n >= 1
        and x["view_to_ref"].shape == (1, n, 4, 4)
        and x["K"].shape == (1, n, 3, 3)
        and x["view_valid"].all().item(),
        "Expected calibrated valid views",
    )
    return n


def inverse(T):
    out = T.clone()
    R = T[..., :3, :3].mT
    out[..., :3, :3] = R
    out[..., :3, 3:] = -(R @ T[..., :3, 3:])
    return out


def transform(x, quarter=0, anchor=0):
    """Return the transformed observation and the rigid map new reference -> old."""
    n = check(x)
    require(
        0 <= anchor < n and quarter in range(4),
        "Invalid optical-axis rotation or anchor",
    )
    ix = torch.arange(n, device=x["rgb"].device).roll(-anchor)
    h, w = x["rgb"].shape[-2:]
    P = x["K"].new_tensor([[-0.0, -1.0, h - 1], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    require(h == w, "Expected a square crop")
    P = torch.linalg.matrix_power(P, quarter)
    A = x["view_to_ref"].new_zeros((4, 4))
    A[:3, :3] = P
    A[0:2, 2] = 0
    A[3, 3] = 1
    T = x["view_to_ref"].index_select(1, ix)
    back = T[0, 0] @ A.T
    out = dict(x)
    for key in ("rgb", "mask", "pixel_valid", "depth"):
        if key not in x:
            continue
        out[key] = torch.rot90(
            x[key].index_select(1, ix), -quarter, (-2, -1)
        ).contiguous()
    out["view_valid"] = x["view_valid"].index_select(1, ix)
    out["K"] = P @ x["K"].index_select(1, ix) @ A[:3, :3].T
    out["view_to_ref"] = inverse(back) @ T @ A.T
    out["view_to_ref"][0, 0] = torch.eye(4, device=T.device, dtype=T.dtype)
    if "image_to_crop" in x:
        C = x["image_to_crop"]
        out["image_to_crop"] = P.to(C) @ C.index_select(1, ix)
    return out, back


def restore(R, t, T):
    return T[:3, :3] @ R, t @ T[:3, :3].T + T[:3, 3]


def shortlist(y, back=None, k=10):
    """Extract the learned winner and other viable modes, in common coordinates."""
    valid = y["valid"].bool()
    score = y["ranking_logit"].float().masked_fill(~valid, -torch.inf)
    ids = score.argsort(descending=True, stable=True)[:k]
    # Keep the tie-breaking invariant but reduce the winner check to one
    # device-to-host flag, including the usual all-valid case.
    winner = y.get("selected")
    if ids.numel() and winner is not None:
        require(
            bool((~valid.any()) | (ids[0] == winner)), "Network winner not retained"
        )
    elif bool(valid.any()):
        require(int(ids[0]) == int(y["selected"]), "Network winner not retained")
    R, t = y["R"][ids].float(), y["t"][ids].float()
    if back is not None:
        R, t = restore(R, t, back)
    return dict(
        R=R,
        t=t,
        valid=valid[ids],
        q=y["score"][ids].float(),
        logit=score[ids],
        hit=y["p_hit"][ids].float(),
        mm=y["bop25_mm_score"][ids].float(),
        ids=ids,
    )
