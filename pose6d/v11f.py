"""V11-F. Single instance / camera rig, calibrated CAD, no detector or pilot state."""

import torch
from torch import nn

from tools.v11_final_spec import layers
from .pretrained import SHA
from .v11f_render import templates

FORMAT = "v11f.rgb-surface.1"
TOTAL = 798793174
TRAINABLE = 546032086
FIELDS = frozenset(
    (
        "rgb",
        "depth",
        "mask",
        "K",
        "view_to_ref",
        "points",
        "normals",
        "diameter",
        "faces",
        "vertices",
        "symmetries",
        "sym_valid",
        "symmetry_axis",
        "pixel_valid",
        "view_valid",
        "image_to_crop",
        "vertex_rgb",
        "texture",
        "uv_map",
    )
)


class V11Final(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = layers(materialize=True)
        if (
            sum(p.numel() for p in self.parameters()) != TOTAL
            or sum(p.numel() for p in self.parameters() if p.requires_grad) != TRAINABLE
        ):
            raise ValueError("Parameter allocation differs from V11-F ledger")

    def groups(self):
        body = [
            p
            for name, p in self.bank.named_parameters()
            if p.requires_grad and not name.startswith("visual.")
        ]
        groups = [
            dict(
                params=[p for p in body if (p.ndim > 1) == decay],
                lr_scale=1.0,
                weight_decay=0.04 if decay else 0.0,
            )
            for decay in (True, False)
        ]
        return groups + self.bank["visual"].parameter_groups()

    def forward(self, x, y=None, step=0, draw=0, *, audit=False):
        from .v11f_match import match
        from .v11f_pose import pose

        if (
            not x.keys() <= FIELDS
            or x["vertices"].shape[0] != 1
            or x["faces"].shape[0] != 1
        ):
            raise ValueError(f"Unexpected V11-F input {x.keys()-FIELDS}")
        if ("uv_map" in x) != ("texture" in x):
            raise ValueError("UV coordinates and texture must be supplied together")
        if x["rgb"].shape[-2] != x["rgb"].shape[-1]:
            raise ValueError("Require a square calibrated crop")
        # Only mesh assets are read to construct appearance. No depth from a query image.
        drop = self.training and (draw * 7919 + 53) % 100 < 15
        temp = templates(x, self.training, phase=(draw // 7) % 3, drop_color=drop)
        data = dict(
            x,
            point_rgb=temp.pop("point_rgb"),
            rgb_valid=temp.pop("rgb_valid"),
            templates=temp,
        )
        features = match(self.bank, data, y)
        out = pose(self.bank, data, features, y, step=step)
        if y is not None:
            if features["stats"].keys() & out["stats"].keys():
                raise ValueError("Duplicated loss keys")
            front, back = features["loss"], out["loss"]
            out["loss"] = front + back
            out["stats"] = {
                **features["stats"],
                **out["stats"],
                "pose_loss_total": back.detach(),
                "rgb_fraction": data["rgb_valid"].mean(),
            }
            if audit:
                out["branches"] = dict(
                    matching=front,
                    pose=back,
                    locations=features["uv"],
                    logit=features["logit"],
                )
        return out

    def export(self, step, elapsed):
        names = {k for k, v in self.named_parameters() if v.requires_grad}
        body = {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith("bank.visual.") or k in names
        }
        return dict(
            format=FORMAT, model=body, step=step, elapsed_s=elapsed, vision_sha=SHA
        )

    def restore(self, payload):
        if payload.get("format") != FORMAT or payload.get("vision_sha") != SHA:
            raise ValueError(
                "Requires a genuine V11-F checkpoint and its verified DINOv3 base"
            )
        expected = self.export(0, 0)["model"]
        incoming = payload["model"]
        if incoming.keys() != expected.keys() or any(
            p.dtype != expected[k].dtype or p.shape != expected[k].shape
            for k, p in incoming.items()
        ):
            raise ValueError("Missing or incompatible V11-F layers")
        self.load_state_dict(incoming, strict=False)


def load_model(device, payload=None):
    torch.backends.mha.set_fastpath_enabled(False)
    net = V11Final()
    if payload is not None:
        net.restore(payload)
    return net.to(device)
