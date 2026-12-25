"""High-precision continuation of V11s. Existing poses are the no-step alternative."""

import math
import torch
from pose6d.pretrained import SHA
from pose6d import v11f as base
from . import v11s_model as parent, v11t_precision as precision, v11t_context as context
from .v11f_roles_model import _local as bind
from .v11_state import require

FORMAT = "v11t.precision.1"
NAME = "v11t_precision"
START = 56000
KEY = parent.KEY
SCALE = 10.0
WARMUP = 160
EXTRA_CONFIG = dict(
    **parent.EXTRA_CONFIG,
    polish_lr_scale=SCALE,
    polish_warmup=WARMUP,
    shared_lr_multiplier=0.6,
    rank_continue_multiplier=0.40,
    polish_top=precision.K_TOP,
    polish_radii=list(precision.WIDTHS),
    polish_head="precision.metric.1"
)


def _sizes():
    with torch.device("meta"):
        head = precision.PrecisionRefiner()
    params = list(head.parameters())
    return sum(p.numel() for p in params), tuple(
        sum((p.ndim > 1) == q for p in params) for q in (True, False)
    )


ADDED, NEW_GROUPS = _sizes()
GROUP_SIZES = parent.GROUP_SIZES + NEW_GROUPS
STATES = sum(GROUP_SIZES)
TOTAL = TRAINABLE = parent.TOTAL + ADDED


def _features(m, g, f, *args):
    out = parent._read_verifier(m, g, f, *args)
    out["_precision_map"] = (f["p2"], *out["_rank_inputs"][:2])
    return out


def _targets(
    y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
):
    result = parent._loss(
        y, g, features, probs, seed, initial, states, trials, pre, out, teacher_factor
    )
    out["_fine_labels"] = out["_rank_targets"]
    return result


class TrainingModel(parent.TrainingModel):
    # P2 features and ranker tokens are returned by the same forward. No
    # additional encoder pass for the full-resolution alignment measurements.
    backbone = bind(parent._path, _read_verifier=_features, _loss=_targets)()

    def __init__(self):
        super().__init__()
        self.polisher = precision.PrecisionRefiner()
        require(
            sum(p.numel() for p in self.parameters() if p.requires_grad) == TOTAL
            and len(list(self.parameters())) == STATES,
            "Parameter count",
        )

    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        x, y = parent.joint.compact(x, y)
        out = super().forward(x, y, step=step, draw=draw, audit=audit)
        f, hidden, camera = out.pop("_precision_map")
        labels = out.pop("_fine_labels", None)
        inputs = {
            k: out[k]
            for k in (
                "R",
                "t",
                "centroid",
                "valid",
                "outline",
                "view_support",
                "camera_trust",
                "bop_logits",
                "selected",
                "score",
                "bop25_mm_score",
                "p_hit",
                "visible_score",
                "ranking_logit",
                "quality_logit",
            )
        }
        head, latent, relevance = self.polisher.rank_context(
            x, inputs, f, hidden, camera
        )
        out.update({"parent_" + k: out[k] for k in head})
        out.update(head)
        # Labels are never visible to the pose update or its acceptance gate.
        visible = {
            k: out[k]
            for k in ("valid", "R", "t", "camera_trust", "selected", "ranking_logit")
        }
        trial = self.polisher(x, visible, f, latent)
        with torch.autocast(x["rgb"].device.type, enabled=False):
            coarse_R, coarse_t = out["R"], out["t"]
            ids = trial["ids"]
            # Never overwrite padding or make a rejected slot valid.
            updated_R = coarse_R.index_copy(
                0,
                ids,
                torch.where(trial["accept"][:, None, None], trial["R"], coarse_R[ids]),
            )
            updated_t = coarse_t.index_copy(
                0, ids, torch.where(trial["accept"][:, None], trial["t"], coarse_t[ids])
            )
            accepted = (
                out["valid"]
                .new_zeros(len(out["valid"]))
                .scatter(0, ids, trial["accept"])
            )
            out.update(
                coarse_R=coarse_R,
                coarse_t=coarse_t,
                R=updated_R,
                t=updated_t,
                coarse_centroid=out["centroid"],
                polish_accept=accepted,
                polish_ids=ids,
                polish_trust=trial["logit"].sigmoid(),
                centroid=updated_t + updated_R @ x["points"][0].float().mean(0),
            )
            if y is not None:
                extra, stats = precision.objective(x, y, trial)
                rank_loss, rank_stats = context.ranking_loss(
                    x, y, out, relevance, labels
                )
                stats.update(rank_stats)
                out["loss"] = out["loss"] + extra + rank_loss
                out["stats"]["pose_loss_total"] = (
                    out["stats"]["pose_loss_total"]
                    + extra.detach()
                    + rank_loss.detach()
                )
                out["stats"].update(stats)
                if audit:
                    out["branches"]["precision"] = extra
                    out["branches"]["context_rank"] = rank_loss
        return out

    def groups(self):
        groups = super().groups()
        for decay in (True, False):
            groups.append(
                dict(
                    params=[
                        p for p in self.polisher.parameters() if (p.ndim > 1) == decay
                    ],
                    lr_scale=SCALE,
                    weight_decay=0.04 if decay else 0.0,
                )
            )
        require(
            tuple(len(g["params"]) for g in groups) == GROUP_SIZES
            and len({id(p) for g in groups for p in g["params"]}) == STATES,
            "Precision group drift",
        )
        return groups

    def export(self, step, elapsed):
        raw = base.V11Final.export(self, step, elapsed)
        require(len(raw["model"]) == STATES, "Incomplete V11t export")
        return dict(raw, format=FORMAT)

    def restore(self, payload):
        cfg = payload["config"]
        step = payload["step"]
        initial = cfg["name"] == parent.NAME
        expected = self.export(0, 0)["model"]
        incoming = payload["model"]
        required = {k for k in expected if not initial or not k.startswith("polisher.")}
        require(
            (
                step == START
                and cfg["start"] == parent.START
                and all(cfg[k] == v for k, v in parent.EXTRA_CONFIG.items())
                if initial
                else cfg["name"] == NAME
                and cfg["start"] == START
                and step > START
                and all(cfg[k] == v for k, v in EXTRA_CONFIG.items())
            )
            and payload["format"]
            == cfg["format"]
            == (parent.FORMAT if initial else FORMAT)
            and cfg["params"]
            == cfg["trainable"]
            == (parent.TOTAL if initial else TOTAL)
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
            "Incompatible V11t checkpoint",
        )
        self.load_state_dict({**self.state_dict(), **incoming}, strict=True)
        self._source = (initial, step, START)
        self._tuning = parent.full.policy(cfg)
        self._rates = self._tuning[0]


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
        and parent.full.policy(cfg) == net._tuning
        and cfg["params"] == cfg["trainable"] == TOTAL
        and all(cfg[k] == v for k, v in EXTRA_CONFIG.items()),
        "Bad optimizer config",
    )
    groups = net.groups()
    n = len(parent.GROUP_SIZES)
    opt = torch.optim.AdamW(
        groups[:n] if initial else groups, lr=cfg["lr"], betas=(0.9, 0.95), fused=True
    )
    require(len(adam["param_groups"]) == len(opt.param_groups), "Group count")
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
        clock = step - (0 if j < 4 else 48000 if j < 12 else 52000 if j < 14 else START)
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
        for g in groups[n:]:
            opt.add_param_group(g)
    require(len(opt.state) == index and len(opt.param_groups) == 16, "State migration")
    return opt


def set_lr(opt, lr, step, cfg):
    require(
        math.isfinite(lr) and lr >= 0 and step > START and cfg["start"] == START,
        "Bad clock",
    )
    for i, g in enumerate(opt.param_groups):
        # The new corrector starts fresh. Keep a conservative adaptation rate
        # for the backbone and the already calibrated early-rank groups.
        scale = (
            cfg["shared_lr_multiplier"]
            if i < 12
            else (
                cfg["rank_continue_multiplier"]
                if i < 14
                else min(1.0, (step - START) / WARMUP)
            )
        )
        g["lr"] = lr * g["lr_scale"] * scale
