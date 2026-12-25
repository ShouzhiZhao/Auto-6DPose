"""Dual128 continuation model with distinct solver and assignment masks.

The already published dual128 sources remain immutable. This implementation
preserves the query attention, solver and inference path. Valid observations
keep their assignment gradients even when the predicted camera gate is shut.
"""

import math
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.nn.functional as F

from . import v11f_dual128_model as base, v11f_dual128_pose as dual
from . import v11f_assignment_objective as objective
from .v11f_dual128_pose import A, _run, _prior, _proper6, _unit, _exp
from .v11f_roles_model import _local
from .v11_state import require


class Assignment(NamedTuple):
    solver: torch.Tensor
    supervision: torch.Tensor


def distributions(affinity, quality, dust, valid, camera_active):
    """Return normalized 8-peak-plus-null distributions for each query."""
    scores = affinity + quality
    null = dust[None, ..., None].expand(len(scores), -1, -1, -1)
    packed = torch.cat([scores.masked_fill(~valid[None], -1e4), null], -1)
    # The gate only decides which observations may enter geometric fitting.
    # The original camera attention mask is retained in _seed below.
    supervision = packed.log_softmax(-1)
    masked = scores.masked_fill(~(valid & camera_active[:, None, None])[None], -1e4)
    solver = torch.cat([masked, null], -1).log_softmax(-1)
    return Assignment(solver, supervision)


# The signed dual128 seed up to its final normalization. Keeping both
# distributions here avoids another query forward or a second attention graph.
def _seed(bank, g, f):
    init = bank["initialization"]
    token = f["token"]
    camera_active = g["w"] > 1e-4
    observable = f["valid"].bool()
    live = observable & camera_active[:, None, None]
    surface = f["surface"][:512]
    keys = token + surface[None, :, None].to(token) * 0.25
    keys = keys.flatten(0, 2)[None]
    valid = live.flatten()[None]
    keys = torch.cat((keys, torch.zeros_like(keys[:, :1])), 1)
    padding = ~torch.cat((valid, ~valid.any(-1, keepdim=True)), 1)
    query = init["queries"].weight[None]
    for read, self_attn in zip(init["read"], init["interact"], strict=True):
        query = _run(read, query, keys, padding)
        query = _run(self_attn, query.reshape(4, 16, -1)).reshape(1, A, -1)
    query = query[0]
    head = init["seed"](query).float()
    descriptor = init["assignment"](query).float()
    with torch.autocast(token.device.type, enabled=False):
        base, has_depth = _prior(g, f)
        # Deterministic coverage of SO(3) at random initialization. No query index
        # enters the downstream verifier.
        n = torch.arange(A, device=base.device).remainder(16).float()
        angle = n * 2.39996323
        z = 1 - 2 * (n + 0.5) / 16
        s = (1 - z.square()).sqrt()
        axis = torch.stack((angle.cos() * s, angle.sin() * s, z), -1)
        spread = _exp(axis * (n * 1.324717957).sin()[:, None] * math.pi)
        prior = spread[:, :, :2].mT.flatten(1)
        R = _proper6(prior + 0.35 * head[:, :6])
        # Preserve the learned 16-slot frame. Each additional group explores
        # a different half turn around a principal CAD axis, about the centroid.
        # The dyadic products are independent of eigenvector signs.
        with torch.no_grad():
            xyz = g["canonical_X"] / g["d"]
            axes = torch.linalg.eigh(xyz.T @ xyz)[1].T
            eye = torch.eye(3, device=R.device)
            flips = 2 * axes[:, :, None] * axes[:, None, :] - eye
            rotations = torch.cat([eye[None], flips]).repeat_interleave(16, 0)
        R = R @ rotations
        scale = torch.where(has_depth, 0.1, 0.65)
        # Camera-plane centre, log distance and pose confidence must have
        # independent outputs. A negative quality label must never reduce Z.
        delta = F.pad(head[:, 6:8].tanh(), (0, 1))
        u = base * torch.exp(scale * head[:, 8:9].tanh()) + g["d"] * 0.5 * delta
        key = _unit(token.float().unflatten(-1, (3, 256)).mean(-2))
        affinity = (_unit(descriptor) @ key.flatten(0, 2).T).reshape(
            A, *live.shape
        ) * 10
        quality = f["logit"].float().clamp(-24, 24)
        dust = f["null_logit"].float().clamp(-24, 24)
        probs = distributions(affinity, quality, dust, observable, camera_active)
        return R, u, probs, head[:, 9]


def _initial(g, features, R, u, probs):
    return dual._initial(g, features, R, u, probs.solver)


def _loss(y, g, features, probs, *args):
    # Keep the original GT visibility, identity, symmetry, negative and
    # missing-observation rules. The learned camera gate is not a label.
    if "local_spatial_loss" in features["stats"]:
        return objective.training_loss(y, g, features, probs, *args)
    return dual._loss(y, g, features, probs.supervision, *args)


_supervised_pose = _local(dual.pose, _seed=_seed, _initial=_initial, _loss=_loss)


def pose(bank, x, features, y=None, *, step=0):
    if y is None:
        return dual.pose(bank, x, features, step=step)
    if bank["local"]["search"].training:
        objective.add_spatial(x, y, features)
    return _supervised_pose(bank, x, features, y, step=step)


class TrainingModel(base.TrainingModel):
    def __init__(self):
        super().__init__()
        previous = self.bank["local"]["search"]
        search = objective.SupervisedPeaks(
            chunk_size=previous.chunk_size, sigma_floor=previous.sigma_floor
        )
        search.load_state_dict(previous.state_dict(), strict=True)
        self.bank["local"]["search"] = search

    # Private function namespace, no monkey patching of the running model.
    forward = _local(base.TrainingModel.forward, dual=SimpleNamespace(pose=pose))


def load_model(device, payload):
    """Resume dual128 as-is. Do not repeat the earlier 16-to-64 expansion."""
    cfg = payload["config"]
    original = payload["model"][base.KEY]
    require(
        cfg["name"] in ("v11f_dual128", "v11f_assignment")
        and cfg["format"] == payload["format"] == base.FORMAT
        and cfg["proposal_slots"] == [64, 64]
        and cfg["params"] == base.TOTAL
        and cfg["trainable"] == base.TRAINABLE
        and original.shape == (64, 768)
        and original.dtype == torch.float32,
        "Expected an existing dual128 checkpoint",
    )
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    net.restore(payload)
    if torch.device(device).type == "cpu":
        exported = net.export(payload["step"], payload["elapsed_s"])["model"]
        require(
            exported.keys() == payload["model"].keys()
            and all(torch.equal(v, payload["model"][k]) for k, v in exported.items()),
            "Checkpoint tensors changed during continuation",
        )
    require(
        torch.equal(net.get_parameter(base.KEY).detach().cpu(), original.cpu())
        and torch.isfinite(original).all(),
        "Lost or invalid dual128 queries",
    )
    net._dual_source = (False, payload["step"])
    return net.to(device)
