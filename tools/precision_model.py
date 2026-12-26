"""One inference path for calibrated image and rig requests."""

import torch
from torch import nn
from pose6d.rendering import templates
from . import pose_proposals, pose_ranker
from .network_layers import layers
from .precision_refinement import PrecisionRefiner
from .joint_refinement import compact
from .surface_roles import match_roles
from .validation import require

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


class PoseModel(nn.Module):
    """Generate and verify 128 hypotheses, rerank and refine the strongest four."""

    def __init__(self, encoder):
        super().__init__()
        self.bank = layers(encoder)
        self.ranker = pose_ranker.NeuralPoseRanker()
        self.polisher = PrecisionRefiner()

    def backbone(self, x):
        require(
            x.keys() <= FIELDS
            and x["vertices"].shape[0] == x["faces"].shape[0] == 1
            and ("texture" in x) == ("uv_map" in x)
            and x["rgb"].size(-1) == x["rgb"].size(-2),
            "Invalid pose network CAD or camera input",
        )
        from .inference_cache import active

        ids = torch.arange(4096, device=x["points"].device)
        scope = active()
        slot = scope.slot(x, self.bank) if scope is not None else None
        cold = slot is not None and "surface" not in slot
        if slot is not None and not cold:
            temp = slot["templates"].copy()
        else:
            temp = templates(x)
            if cold:
                slot["templates"] = temp.copy()
        data = dict(
            x,
            point_rgb=temp.pop("point_rgb"),
            rgb_valid=temp.pop("rgb_valid"),
            templates=temp,
        )
        features = match_roles(self.bank, data, ids, slot=slot)
        if cold:
            scope.refresh(x, slot)
        return pose_proposals.pose(self.bank, data, features)

    @torch.inference_mode()
    def forward(self, x):
        x = compact(x)
        out = self.backbone(x)
        features = out.pop("_rank_inputs")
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
            out.update(pose_ranker.select(out, pred))
        f, hidden, camera = out.pop("_precision_map")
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
        head, latent, _ = self.polisher.rank_context(x, inputs, f, hidden, camera)
        out.update({"parent_" + k: out[k] for k in head})
        out.update(head)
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
        return out
