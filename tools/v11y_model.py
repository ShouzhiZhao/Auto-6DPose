"""Full DINOv3 continuation for the V11X dual-128 network.

Both image and rendered-template branches already call the same Visual module.
Its encoder remains in deterministic eval mode (RoPE jitter disabled) while
autograd covers its patch embedding, special tokens, transformer and norm.
The unmasked DINO forward includes 0 * mask_token. Keep this parameter in the
optimizer without decay and without inventing a masked-pretraining objective.
"""

from __future__ import annotations

import math
import torch
from pose6d.pretrained import SHA
from . import v11x_model as parent
from .v11_state import require

PARENT = parent.RUN
RUN = "v11y_full"
FORMAT = "v11y.full.1"
KEY = parent.KEY
TOTAL = TRAINABLE = parent.TOTAL
START = 48000
OLD_STATES = 1113
STATES = 1400
SCALES = (0.005, 0.01, 0.02, 0.035)
WARMUP = 500
GROUP_SIZES = (373, 684, 16, 40, 25, 64, 24, 60, 24, 60, 8, 22)
PREFIX = "bank.visual.encoder."
TOKENS = ("cls_token", "storage_tokens", "mask_token")


def policy(cfg):
    scales = tuple(cfg.get("dino_scales", SCALES))
    warm = cfg.get("dino_warmup", WARMUP)
    require(
        len(scales) == 4
        and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in scales)
        and list(scales) == sorted(scales)
        and scales[-1] <= 0.05
        and type(warm) is int
        and warm >= 0,
        "Bad DINO rate schedule",
    )
    return scales, warm


def _band(key):
    if key.startswith("blocks."):
        block = int(key.split(".")[1])
        if block >= 20:
            return None
        return block // 6
    if key in TOKENS or key in ("patch_embed.proj.weight", "patch_embed.proj.bias"):
        return 0
    if key in ("norm.weight", "norm.bias"):
        return 3
    raise ValueError("Unexpected DINO parameter " + key)


class TrainingModel(parent.TrainingModel):
    def __init__(self):
        super().__init__()
        encoder = self.bank["visual"].encoder
        self._new = frozenset(
            PREFIX + k for k, p in encoder.named_parameters() if not p.requires_grad
        )
        encoder.requires_grad_(True)
        require(
            self._new
            == {
                PREFIX + k
                for k, _ in encoder.named_parameters()
                if _band(k) is not None
            }
            and len(self._new) == STATES - OLD_STATES
            and sum(p.numel() for p in encoder.parameters()) == 303154176
            and sum(p.numel() for p in self.parameters() if p.requires_grad)
            == TRAINABLE
            and len(list(self.parameters())) == STATES
            and set(dict(encoder.named_buffers()))
            == {
                "rope_embed.periods",
                *(f"blocks.{i}.attn.qkv.bias_mask" for i in range(24)),
            },
            "DINO contract changed",
        )
        self._rates = SCALES

    def groups(self):
        # super().groups() uses only the original ordered task and suffix slots,
        # even with the earlier blocks trainable. No optimizer IDs are renumbered.
        groups = super().groups()
        extra = [[] for _ in range(8)]
        for name, p in self.bank["visual"].encoder.named_parameters():
            band = _band(name)
            if band is None:
                continue
            decay = p.ndim > 1 and name not in TOKENS
            extra[2 * band + int(not decay)].append(p)
        for j, params in enumerate(extra):
            groups.append(
                dict(
                    params=params,
                    lr_scale=self._rates[j // 2],
                    weight_decay=0.0 if j % 2 else 0.04,
                )
            )
        require(
            tuple(len(g["params"]) for g in groups) == GROUP_SIZES
            and len({id(p) for g in groups for p in g["params"]}) == STATES,
            "Invalid or duplicated AdamW parameter",
        )
        return groups

    def export(self, step, elapsed):
        # The inherited export includes all trainable DINO parameters. Fixed
        # buffers are reconstructed from the SHA-verified DINOv3 source.
        result = super().export(step, elapsed)
        require(
            len(result["model"]) == STATES and self._new <= result["model"].keys(),
            "Incomplete full encoder export",
        )
        result["format"] = FORMAT
        return result

    def restore(self, payload, *, rehearsal=False):
        cfg = payload["config"]
        step = payload["step"]
        incoming = payload["model"]
        initial = cfg["name"] == PARENT
        start = (
            step
            if rehearsal and initial
            else cfg.get("start", START) if rehearsal else START
        )
        expected = self.export(0, 0)["model"]
        required = expected.keys() - self._new if initial else expected.keys()
        require(
            type(step) is int
            and (start in (47000, 47500) if rehearsal else start == START)
            and (
                step == start
                if initial
                else cfg["name"] == RUN and cfg["start"] == start and step > start
            )
            and payload["format"]
            == cfg["format"]
            == (parent.FORMAT if initial else FORMAT)
            and cfg["params"] == TOTAL
            and cfg["trainable"] == (parent.TRAINABLE if initial else TRAINABLE)
            and cfg["proposal_slots"] == [64, 64]
            and payload["vision_sha"] == cfg["vision_sha256"] == SHA
            and incoming.keys() == required
            and all(
                isinstance(t, torch.Tensor)
                and t.dtype == expected[k].dtype
                and t.layout == torch.strided
                and not t.is_meta
                and t.shape == expected[k].shape
                for k, t in incoming.items()
            ),
            "Unexpected V11Y checkpoint or parent",
        )
        # Strictly load all parameters while supplying only the verified static
        # base tensors missing in the matching serialization format.
        self.load_state_dict({**self.state_dict(), **incoming}, strict=True)
        require(
            torch.equal(self.get_parameter(KEY).detach().cpu(), incoming[KEY].cpu())
            and torch.isfinite(incoming[KEY]).all(),
            "Invalid dual query weights",
        )
        self._dual_source = (False, step)
        self._source = (initial, step, start)
        self._tuning = None if initial else policy(cfg)
        self._rates = SCALES if initial else self._tuning[0]


def _load(device, payload, rehearsal):
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    net.restore(payload, rehearsal=rehearsal)
    if torch.device(device).type == "cpu":
        out = net.export(payload["step"], payload["elapsed_s"])
        require(
            all(torch.equal(v, out["model"][k]) for k, v in payload["model"].items()),
            "Restored parameter mismatch",
        )
    return net.to(device)


def load_model(device, payload):
    return _load(device, payload, False)


def rehearse(device, payload):
    """Preflight only. Production loading rejects these rehearsal clocks."""
    return _load(device, payload, True)


def _verify_optimizer(groups, adam, step, start):
    offset = 0
    require(len(groups) == len(adam["param_groups"]), "Unexpected group count")
    for i, (cur, saved) in enumerate(zip(groups, adam["param_groups"], strict=True)):
        end = offset + len(cur["params"])
        require(
            saved["params"] == list(range(offset, end))
            and all(
                cur[k] == saved[k]
                for k in (
                    "lr_scale",
                    "weight_decay",
                    "betas",
                    "eps",
                    "amsgrad",
                    "maximize",
                    "fused",
                    "capturable",
                    "differentiable",
                    "foreach",
                )
            ),
            "Changed AdamW parameter order or schedule",
        )
        for p, j in zip(cur["params"], saved["params"], strict=True):
            s = adam["state"][j]
            require(
                s.keys() == {"exp_avg", "exp_avg_sq", "step"}
                and s["step"].numel() == 1
                and s["step"].item() == (step if i < 4 else step - start)
                and s["exp_avg"].dtype == p.dtype == s["exp_avg_sq"].dtype
                and s["exp_avg"].shape == p.shape == s["exp_avg_sq"].shape,
                f"Invalid AdamW moments or clock at {j}",
            )
        offset = end
    require(adam["state"].keys() == set(range(offset)), "Wrong AdamW slot set")


def optimizer(net, adam, cfg):
    initial, step, start = net._source
    tuning = policy(cfg)
    require(
        cfg["name"] == RUN
        and cfg["format"] == FORMAT
        and cfg["start"] == start
        and cfg["trainable"] == cfg["params"] == TOTAL
        and (initial or tuning == net._tuning),
        "Wrong V11Y optimizer configuration",
    )
    net._rates = tuning[0]
    groups = net.groups()
    opt = torch.optim.AdamW(
        groups[:4] if initial else groups, lr=cfg["lr"], betas=(0.9, 0.95), fused=True
    )
    _verify_optimizer(opt.param_groups, adam, step, start)
    opt.load_state_dict(adam)
    # Lazy initialization is intentional: the new parameters have no historical
    # first or second moments and require a fresh bias-correction clock.
    if initial:
        for group in groups[4:]:
            opt.add_param_group(group)
    opt._v11y = (start, tuning)
    require(
        len(opt.state) == (OLD_STATES if initial else STATES)
        and len(opt.param_groups) == len(GROUP_SIZES),
        "Incomplete optimizer",
    )
    return opt


def set_lr(opt, lr, step, cfg):
    """step is the absolute update about to run. Warm up only the new groups."""
    scales, warm = policy(cfg)
    start = cfg["start"]
    require(
        opt._v11y == (start, (scales, warm))
        and step > start
        and math.isfinite(lr)
        and lr >= 0,
        "Changed V11Y learning rate clock",
    )
    alpha = min(1.0, (step - start) / warm) if warm else 1.0
    for i, g in enumerate(opt.param_groups):
        g["lr"] = lr * g["lr_scale"] * (alpha if i >= 4 else 1.0)
