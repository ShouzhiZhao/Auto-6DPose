"""Continuation of the sealed V11-F assignment network, with no state migration.

The verifier returns a relative distribution over survivors derived from its
supervised ranking logits. Absolute hit probabilities and BOP scores retain
their original meanings. During refinement only, the depth residual receives
a fractional reliability when the corrected pixel crosses a depth boundary.
"""

from __future__ import annotations

from types import SimpleNamespace
import torch

from pose6d import v11f_pose as geometry
from . import v11f_assignment as assignment, v11f_dual128_pose as dual
from .v11f_dual128_model import FORMAT, TOTAL, TRAINABLE, KEY
from .v11f_roles_model import _local as bind
from .v11_state import require

PARENT = "v11f_assignment"
RUN = "v11x_repair"


def relative(logits, keep):
    """Softmax of the same logits used for ranking supervision; empty sets return zeros."""
    return logits.masked_fill(~keep, torch.finfo(logits.dtype).min).softmax(-1) * keep


def _verify(*args):
    out = dual._verify_all(*args)
    # Both BCE and within-set rank use the sum of the last two head channels.
    # Neither channel in isolation is an identifiable rank or a probability.
    out["ranking_logit"] = out["quality_logit"]
    out["mode_probs"] = relative(out["ranking_logit"], out["valid"])
    return out


def corrected_observations(g, X, R, u, obs, prec, phase):
    """Use depth only from a validated pixel. Preserve the two-dimensional constraint.

    obs is the output of the original local association. Its measured flag
    certifies the pre-correction depth. If a correction loses support, reuse
    that certified 3D point with a Cauchy weight based on pixel displacement.
    A new valid foreground ray remains useful even when its depth is missing.
    """
    gain = prec.sigmoid()
    delta = prec[:, None, :, :2].tanh() * (2.0, 1.0, 0.5)[phase]
    point = obs["uv"] + delta
    with torch.no_grad():
        # Same sensor channels and visibility envelope as geometry._local.
        mask, _, _, z, smooth, usable = geometry._sample(
            g["sensor"], point, g["side"], "nearest"
        ).unbind(-1)
        old_z = geometry._sample(g["z"], obs["uv"], g["side"], "nearest")[..., 0]
        _, xyz = geometry._project(g, X, R, u)
        on_target = (mask > 0.5) & (usable > 0.5)
        tol = 0.06 * g["d"]
        good = (
            on_target
            & (smooth > 0.5)
            & (z > 0.02)
            & ((xyz[..., 2] - z).abs() <= tol)
            & ((old_z - z).abs() <= tol)
        )
        measured = obs["measured"]
        fallback = measured & ~good
        # Use one native crop pixel as the scale of the reliability kernel.
        # This factor gates only depth in _system and _objective. It must not
        # alter the learned precision of the ray or create a learned escape.
        reliability = (1 + delta.square().sum(-1)).reciprocal()
        depth_weight = torch.where(fallback, reliability, measured.float())
    ray, lift = geometry._rays(g, point)
    world = g["b"][None, :, None] + lift * z[..., None]
    ray = torch.where((fallback & ~on_target)[..., None], obs["ray"], ray)
    world = torch.where(fallback[..., None], obs["world"], world)
    sig = 0.25 + gain[:, :, 3] * (3.0, 1.5, 0.75)[phase]
    w = obs["weight"] * gain[:, None, :, 2] / sig[:, None].square()
    w = w * torch.where(measured, gain[:, None, :, 4], 1.0) * (0.2 + 0.8 * gain[:, None, :, 5])
    return dict(ray=ray, world=world, measured=depth_weight, weight=w)


def _refine(m, g, f, R, u, zbuf, phase):
    with torch.autocast(R.device.type, enabled=False):
        raw, obs, visibility, _ = geometry._local(g, R, u, zbuf, phase)
    tokens, cameras = geometry._pool_views(m["patch"], raw, visibility)
    ctrl, prec = geometry._refine_blocks(m, tokens, cameras, visibility, f["surface"][512:768])
    with torch.autocast(R.device.type, enabled=False):
        X = g["X"][512:768]
        data = corrected_observations(g, X, R, u, obs, prec, phase)
        # measured is a residual weight here. The proposal/metric solvers that
        # require a boolean measured mask still receive their original inputs.
        return geometry._step(g, X, R, u, data, (0.18, 0.1, 0.055)[phase], ctrl)


def _refine_batch(m, g, f, R, u, zbuf, phase):
    # Same chunking and checkpoint boundaries as dual128. Python 3.10
    # compiles the old list comprehension separately from the outer function.
    rows = max(16, min(dual.HYP, 256 // len(g["Q"])))
    parts = []
    for i in range(0, len(R), rows):
        s = slice(i, i + rows)
        parts.append(geometry._run(_refine, m, g, f, R[s], u[s], zbuf[s], phase))
    return (
        torch.cat([part[0] for part in parts]),
        torch.cat([part[1] for part in parts]),
        {key: torch.cat([part[2][key] for part in parts]) for key in parts[0][2]},
    )


_infer = bind(dual.pose, _refine_batch=_refine_batch, _verify_all=_verify)
_supervised = bind(assignment._supervised_pose, _refine_batch=_refine_batch, _verify_all=_verify)
pose = bind(assignment.pose, dual=SimpleNamespace(pose=_infer), _supervised_pose=_supervised)


class TrainingModel(assignment.TrainingModel):
    forward = bind(assignment.TrainingModel.forward, dual=SimpleNamespace(pose=pose))


def load_model(device, payload):
    """Load a verified parent or local continuation of the exact dual128 ABI."""
    cfg = payload["config"]
    source = payload["model"][KEY]
    require(
        cfg["name"] in (PARENT, RUN)
        and cfg["format"] == payload["format"] == FORMAT
        and cfg["proposal_slots"] == [64, 64]
        and cfg["params"] == TOTAL
        and cfg["trainable"] == TRAINABLE
        and source.shape == (64, 768)
        and source.dtype == torch.float32,
        "Expected the assignment or V11x checkpoint",
    )
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    net.restore(payload)
    require(
        torch.equal(net.get_parameter(KEY).detach().cpu(), source.cpu())
        and torch.isfinite(source).all(),
        "Changed or invalid dual128 query table",
    )
    if torch.device(device).type == "cpu":
        out = net.export(payload["step"], payload["elapsed_s"])
        require(
            out["format"] == FORMAT
            and out["model"].keys() == payload["model"].keys()
            and all(torch.equal(v, payload["model"][k]) for k, v in out["model"].items()),
            "Restoring V11x changed exported tensors",
        )
    net._dual_source = (False, payload["step"])
    return net.to(device)
