"""V11-F continuation with 64 learned queries and 64 geometric candidates."""

from __future__ import annotations
import torch
from torch import nn
from pose6d import v11f as base
from . import v11f_roles_model as roles, v11f_dual128_pose as dual
from .v11_state import require

FORMAT = "v11f.dual128.1"
TOTAL = base.TOTAL + 48 * 768
TRAINABLE = base.TRAINABLE + 48 * 768
KEY = "bank.initialization.queries.weight"


def expand_queries(original):
    require(
        original.shape == (16, 768) and original.dtype == torch.float32,
        "Unexpected parent query table",
    )
    table = original.detach().cpu().repeat(4, 1)
    gen = torch.Generator().manual_seed(2540064)
    jitter = torch.randn((48, 768), generator=gen) * (0.03 * table[:16].std())
    table[16:] += jitter
    return table.to(original.device)


def expand_moments(net, adam):
    """Map only the learned query tensor. Preserve parameter IDs and the AdamW clock."""
    query = net.bank["initialization"]["queries"].weight
    indices = [
        idx
        for group, old in zip(net.groups(), adam["param_groups"], strict=True)
        for param, idx in zip(group["params"], old["params"], strict=True)
        if param is query
    ]
    require(len(indices) == 1 and query.shape == (64, 768), "Unknown query parameter")
    idx = indices[0]
    moments = dict(adam["state"][idx])
    for k in ("exp_avg", "exp_avg_sq"):
        v = moments[k]
        require(v.shape == (16, 768) and v.dtype == query.dtype, "Wrong parent moments")
        moments[k] = v.repeat(4, 1)
    return dict(adam, state={**adam["state"], idx: moments})


class TrainingModel(base.V11Final):
    def __init__(self):
        super().__init__()
        init = self.bank["initialization"]
        init["queries"] = nn.Embedding.from_pretrained(
            expand_queries(init["queries"].weight), freeze=False
        )
        require(
            sum(p.numel() for p in self.parameters()) == TOTAL
            and sum(p.numel() for p in self.parameters() if p.requires_grad)
            == TRAINABLE,
            "Unexpected dual128 parameter allocation",
        )

    def export(self, step, elapsed):
        return dict(super().export(step, elapsed), format=FORMAT)

    def restore(self, payload):
        fmt = payload.get("format")
        require(fmt in (base.FORMAT, FORMAT), "Not a V11-F continuation")
        body = payload["model"]
        if fmt == base.FORMAT:
            require(
                payload.get("config", {}).get("name") == "v11f_roles",
                "Only continue the roles checkpoint",
            )
            body = {**body, KEY: expand_queries(body[KEY])}
        super().restore(dict(payload, format=base.FORMAT, model=body))

    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        require(
            x.keys() <= base.FIELDS
            and x["vertices"].shape[0] == x["faces"].shape[0] == 1
            and ("texture" in x) == ("uv_map" in x)
            and x["rgb"].size(-1) == x["rgb"].size(-2),
            "Invalid V11-F CAD or camera input",
        )
        training = self.training
        ids = (
            roles.role_indices(x, draw)
            if training
            else torch.arange(4096, device=x["points"].device)
        )
        from .inference_cache import active
        scope = active() if not training and y is None else None
        slot = scope.slot(x, self.bank) if scope is not None else None
        cold = slot is not None and "surface" not in slot
        if slot is not None and not cold:
            temp = slot["templates"].copy()
        else:
            temp = base.templates(
                x,
                training,
                phase=(draw // 7) % 3 if training else 0,
                drop_color=training and (draw * 7919 + 53) % 100 < 15,
            )
            if cold:
                slot["templates"] = temp.copy()
        data = dict(
            x,
            point_rgb=temp.pop("point_rgb"),
            rgb_valid=temp.pop("rgb_valid"),
            templates=temp,
        )
        features = roles.match_roles(self.bank, data, y, ids, slot=slot)
        if cold:
            scope.refresh(x,slot)
        out = dual.pose(self.bank, data, features, y, step=step)
        if y is not None:
            require(
                not (features["stats"].keys() & out["stats"].keys()),
                "Duplicate metrics",
            )
            front, back = features["loss"], out["loss"]
            out["loss"] = front + back
            diff = ids[:1024] != torch.arange(1024, device=ids.device)
            out["stats"] = {
                **features["stats"],
                **out["stats"],
                "pose_loss_total": back.detach(),
                "rgb_fraction": data["rgb_valid"].mean(),
                "role_changed": diff.any().float(),
                "role_p_changed": diff[:512].float().mean(),
                "role_u_changed": diff[512:768].float().mean(),
                "role_v_changed": diff[768:].float().mean(),
            }
            if audit:
                out["branches"] = dict(
                    matching=front,
                    pose=back,
                    locations=features["uv"],
                    logit=features["logit"],
                    coarse=features["peaks"]["logp_p8"],
                )
        if audit:
            out["role_ids"] = ids
        return out


def load_model(device, payload=None):
    torch.backends.mha.set_fastpath_enabled(False)
    net = TrainingModel()
    if payload is not None:
        net.restore(payload)
    return net.to(device)
