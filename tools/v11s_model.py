"""Continue V11y with a trainable set ranker and independent AdamW state."""

from __future__ import annotations
import math
from types import SimpleNamespace
import torch

from pose6d import v11f as base, v11f_pose as geo
from pose6d.pretrained import SHA
from . import v11y_model as full, v11x_model as xstage, v11y_joint as joint
from . import v11f_dual128_pose as dual, v11s_neural as neural
from .v11f_roles_model import _local as bind
from .v11_state import require

FORMAT = "v11s.rank.1"
NAME = "v11s_rank"
START = 52000
KEY = full.KEY
RANK_SCALE = 8.0
WARMUP = 120
EXTRA_CONFIG = dict(
    rank_lr_scale=RANK_SCALE,
    rank_warmup=WARMUP,
    rank_policy="neural pair attention on V11y NMS survivors, calibrated ordinal and strict heads",
    rank_legacy_nms=True,
    rank_head="NeuralPoseRanker.v1",
)


def _sizes():
    with torch.device("meta"):
        head = neural.NeuralPoseRanker()
    params = list(head.parameters())
    return sum(p.numel() for p in params), tuple(
        sum((p.ndim > 1) == q for p in params) for q in [True, False]
    )


ADDED, NEW_GROUPS = _sizes()
GROUP_SIZES = full.GROUP_SIZES + NEW_GROUPS
STATES = sum(GROUP_SIZES)
TOTAL = TRAINABLE = full.TOTAL + ADDED


def _read_verifier(m, g, f, R, u, zbuf, initial_valid, history):
    """Expose internal features as pure return values, including on recompute.

    All captures are local to one invocation. No persistent hooks, module
    mutation, shared activation cache, or second pass of the backbone.
    """
    values = {}

    def capture_hit(h):
        values["hidden"] = h
        return m["hit"](h)

    def capture_views(*args):
        tokens, cameras = geo._pool_views(*args)
        values["camera"] = cameras
        return tokens, cameras

    verify = bind(dual._verify_all, _pool_views=capture_views)
    scorer = bind(xstage._verify, dual=SimpleNamespace(_verify_all=verify))
    out = scorer(
        dict(m.items(), hit=capture_hit), g, f, R, u, zbuf, initial_valid, history
    )
    out["_rank_inputs"] = (values["hidden"], values["camera"], f["p8"], zbuf, g["w"])
    return out


def _loss(
    y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
):
    # Cache the independent symmetry minima already computed for the V11y loss.
    def errors(*args):
        result = geo.geometric_errors(*args)
        out["_rank_targets"] = (result["mssd_m"].detach(), result["mspd_px"].detach())
        return result

    api = SimpleNamespace(
        geometric_errors=errors, _orbit=geo._orbit, _masked=geo._masked
    )
    return bind(joint.precision_loss, geo=api)(
        y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
    )


def _path():
    routing = SimpleNamespace(
        _infer=bind(xstage._infer, _verify_all=_read_verifier),
        _supervised=bind(xstage._supervised, _verify_all=_read_verifier),
        pose=xstage.pose,
        TrainingModel=xstage.TrainingModel,
    )
    return bind(joint.forward_fn, xstage=routing, precision_loss=_loss)(False)


class TrainingModel(full.TrainingModel):
    backbone = _path()

    def __init__(self):
        super().__init__()
        self.ranker = neural.NeuralPoseRanker()
        require(
            sum(p.numel() for p in self.parameters() if p.requires_grad) == TOTAL
            and len(list(self.parameters())) == STATES,
            "Incorrect ranker allocation",
        )

    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        x, y = joint.compact(x, y)
        out = self.backbone(x, y, step=step, draw=draw, audit=audit)
        features = out.pop("_rank_inputs")
        targets = out.pop("_rank_targets", None)
        # Predict from the identical inference-only subset for training and test.
        inputs = {
            k: out[k]
            for k in (
                "R",
                "centroid",
                "outline",
                "view_support",
                "valid",
                "quality_logit",
                "bop_logits",
            )
        }
        pred = self.ranker(x, inputs, *features)
        with torch.autocast(x["rgb"].device.type, enabled=False):
            out.update(neural.select(out, pred))
            if y is not None:
                require(targets is not None, "Missing pose labels")
                extra, stats = neural.objective(y, x, out, pred, features[3], targets)
                out["loss"] = out["loss"] + extra
                out["stats"].update(stats)
                out["stats"]["pose_loss_total"] = (
                    out["stats"]["pose_loss_total"] + extra.detach()
                )
                if audit:
                    out["branches"]["rank"] = extra
        return out

    def groups(self):
        groups = super().groups()
        for decay in (True, False):
            ps = [p for p in self.ranker.parameters() if (p.ndim > 1) == decay]
            groups.append(
                dict(
                    params=ps, lr_scale=RANK_SCALE, weight_decay=0.04 if decay else 0.0
                )
            )
        require(
            tuple(len(g["params"]) for g in groups) == GROUP_SIZES
            and len({id(p) for g in groups for p in g["params"]}) == STATES,
            "Incorrect optimizer order",
        )
        return groups

    def export(self, step, elapsed):
        raw = base.V11Final.export(self, step, elapsed)
        require(len(raw["model"]) == STATES, "Incomplete V11s export")
        return dict(raw, format=FORMAT)

    def restore(self, payload):
        cfg = payload["config"]
        step = payload["step"]
        initial = cfg["name"] == full.RUN
        expected = self.export(0, 0)["model"]
        incoming = payload["model"]
        required = {k for k in expected if not initial or not k.startswith("ranker.")}
        require(
            (
                step == START and cfg["start"] == full.START
                if initial
                else cfg["name"] == NAME
                and cfg["start"] == START
                and step > START
                and all(cfg[k] == v for k, v in EXTRA_CONFIG.items())
            )
            and payload["format"]
            == cfg["format"]
            == (full.FORMAT if initial else FORMAT)
            and cfg["params"] == cfg["trainable"] == (full.TOTAL if initial else TOTAL)
            and not cfg["joint_pnp"]
            and cfg["proposal_slots"] == [64, 64]
            and payload["vision_sha"] == cfg["vision_sha256"] == SHA
            and required == incoming.keys()
            and all(
                isinstance(v, torch.Tensor)
                and not v.is_meta
                and v.shape == expected[k].shape
                and v.dtype == expected[k].dtype
                and v.layout == torch.strided
                for k, v in incoming.items()
            ),
            "Incompatible V11s checkpoint",
        )
        self.load_state_dict({**self.state_dict(), **incoming}, strict=True)
        self._source = (initial, step, START)
        self._tuning = full.policy(cfg)
        self._rates = self._tuning[0]
        require(
            torch.equal(self.get_parameter(KEY).detach().cpu(), incoming[KEY].cpu()),
            "Queries changed",
        )


def load_model(device, payload):
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    net.restore(payload)
    return net.to(device)


def optimizer(net, adam, cfg):
    initial, step, start = net._source
    require(
        start == START == cfg["start"]
        and cfg["name"] == NAME
        and cfg["format"] == FORMAT
        and full.policy(cfg) == net._tuning
        and cfg["params"] == cfg["trainable"] == TOTAL
        and all(cfg[k] == v for k, v in EXTRA_CONFIG.items()),
        "Rank optimizer configuration changed",
    )
    groups = net.groups()
    old = len(full.GROUP_SIZES)
    opt = torch.optim.AdamW(
        groups[:old] if initial else groups, lr=cfg["lr"], betas=(0.9, 0.95), fused=True
    )
    require(
        len(adam["param_groups"]) == len(opt.param_groups),
        "Wrong number of AdamW groups",
    )
    index = 0
    for j, (current, saved) in enumerate(
        zip(opt.param_groups, adam["param_groups"], strict=True)
    ):
        ids = saved["params"]
        require(
            ids == list(range(index, index + len(current["params"])))
            and all(
                current[k] == saved[k]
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
            "AdamW group drift",
        )
        clock = step - (0 if j < 4 else full.START if j < old else START)
        for i, p in zip(ids, current["params"], strict=True):
            item = adam["state"][i]
            require(
                set(item) == {"step", "exp_avg", "exp_avg_sq"}
                and item["step"].item() == clock
                and item["exp_avg"].shape == item["exp_avg_sq"].shape == p.shape
                and item["exp_avg"].dtype == item["exp_avg_sq"].dtype == p.dtype,
                "Invalid optimizer state",
            )
        index += len(ids)
    require(set(adam["state"]) == set(range(index)), "Extra AdamW moments")
    opt.load_state_dict(adam)
    if initial:
        for group in groups[old:]:
            opt.add_param_group(group)
    require(
        len(opt.param_groups) == len(GROUP_SIZES) and len(opt.state) == index,
        "Slot migration",
    )
    return opt


def set_lr(opt, lr, step, cfg):
    require(
        math.isfinite(lr) and lr >= 0 and step > START and cfg["start"] == START,
        "Invalid V11s LR clock",
    )
    for i, g in enumerate(opt.param_groups):
        g["lr"] = (
            lr
            * g["lr_scale"]
            * (min(1.0, (step - START) / WARMUP) if i >= len(full.GROUP_SIZES) else 1.0)
        )
