"""Optional frozen monocular surface prior. No sensor depth is produced for the pose network."""

import json
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from pose6d.v11f_render import project, raster
from tools.v11_state import require
from tools.prepare_bop import crop_transform

WEIGHTS = "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776"
CONFIG = "a336f3e76fe375aaae17a9aed9130c9f2aa061535d317ec57dcb2f1f02e1dd53"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


class Metric:
    """DA3METRIC-LARGE. No downloads. Only accepts the reviewed config and weights."""

    def __init__(self, weights, device):
        from safetensors import safe_open
        from safetensors.torch import load_file
        from depth_anything_3.cfg import create_object

        self.device = device
        config = Path(__file__).with_name("metric-config.json")
        require(
            digest(weights) == WEIGHTS and digest(config) == CONFIG,
            "DA3METRIC-LARGE checksum mismatch",
        )
        model = create_object(json.loads(config.read_bytes())["config"])
        data = load_file(str(weights))
        state = {k.removeprefix("model."): v for k, v in data.items()}
        with safe_open(str(weights), framework="pt") as f:
            for k, v in (f.metadata() or {}).items():
                if k.startswith("model.") and v in data:
                    state[k[6:]] = data[v]
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def predict(self, view):
        h, w = view.rgb.shape[:2]
        scale = 518 / max(h, w)
        size = tuple(max(1, round(scale * n / 14)) * 14 for n in (h, w))
        rgb = (
            torch.as_tensor(view.rgb, device=self.device).float().permute(2, 0, 1)[None]
            / 255.0
        )
        mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = F.interpolate(
            (rgb - mean) / std,
            size=size,
            mode="bicubic",
            antialias=True,
            align_corners=False,
        )
        x = torch.cat((x, x.flip(-1)))
        enc, _ = self.model.backbone(
            x[:, None], cam_token=None, export_feat_layers=[], ref_view_strategy="first"
        )
        z = self.model._process_depth_head(enc, *size)["depth"].reshape(2, *size)
        focal = 0.5 * (
            float(view.K[0, 0]) * size[1] / w + float(view.K[1, 1]) * size[0] / h
        )
        return torch.stack((z[0], z[1].flip(-1))) * (focal / 300)

    @torch.inference_mode()
    def align(self, view, det, cad, z, rows):
        side = 160
        h, w = det.mask.shape
        transform = crop_transform(det.mask.astype("uint8"), side, 1.35)
        k = z.new_tensor(transform @ view.K)
        rot = z.new_tensor([r["R"] for r in rows]).reshape(-1, 3, 3)
        shift = z.new_tensor([r["t"] for r in rows]) * 0.001
        v = cad["vertices"][0]
        faces = cad["faces"][0]
        ctr = shift + rot @ ((v.amin(0) + v.amax(0)) * 0.5)
        surface = raster(
            project(v, rot, shift, k[None].expand(len(rows), -1, -1)), faces, side
        )[0]
        u = torch.arange(side, device=z.device, dtype=z.dtype)
        pixels = torch.stack(torch.meshgrid(u, u, indexing="xy"), -1)
        coords = (pixels - z.new_tensor(transform[:2, 2])) / float(transform[0, 0])
        grid = (coords + 0.5) * z.new_tensor([2 / w, 2 / h]) - 1
        img = F.grid_sample(z[None], grid[None], align_corners=False)[0]
        mask = F.grid_sample(
            torch.as_tensor(det.mask, device=z.device).float()[None, None],
            grid[None],
            mode="nearest",
            align_corners=False,
        )[0, 0]
        inside = (
            (F.max_pool2d(-mask[None], 5, 1, 2)[0] < -0.5)
            & (img > 0).all(0)
            & img.isfinite().all(0)
        )
        diameter = float(cad["diameter"].item())
        out = []
        for i, row in enumerate(rows):
            p = dict(row)
            valid = inside & (surface[i] > 0)
            if int(valid.sum()) >= 160:
                ratios = (img[:, valid] / surface[i, valid]).log()
                estimate = ratios.mean(0)
                scale = float(estimate.median())
                mad = float((estimate - scale).abs().median())
                diff = float((ratios[0] - ratios[1]).abs().median())
                overlap = float(valid.sum() / (surface[i] > 0).sum().clamp_min(1))
                confidence = min(1.0, overlap / 0.55) / (
                    (1 + (mad / 0.055) ** 2) * (1 + (diff / 0.09) ** 2)
                )
                amount = 0.4 * confidence * scale / (1 + (scale / 0.45) ** 2)
                limit = min(0.055, 0.18 * diameter / max(float(ctr[i, 2]), 0.01))
                delta = float(np.clip(amount, -limit, limit))
                if math.isfinite(delta) and confidence > 0.1 and abs(scale) < 0.55:
                    p["t"] = ((shift[i] + math.expm1(delta) * ctr[i]) * 1000).tolist()
                    p["range"] = {"log_shift": delta, "support": confidence}
            out.append(p)
        return out
