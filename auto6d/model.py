"""Construct the pose network and strictly verify the bundled inference state."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from tools.validation import require

VISION = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
PARAMS, NUMEL = 1654, 853505529
ROOT = Path(__file__).resolve().parents[1]


def tensor_digest(tensors):
    """Bind each CPU tensor by its name, dtype, dimensions and full logical bytes."""
    result = hashlib.sha256()
    for name, t in sorted(tensors.items()):
        require(
            isinstance(t, torch.Tensor)
            and t.device.type == "cpu"
            and t.layout == torch.strided
            and t.dtype == torch.float32,
            f"Invalid tensor {name}",
        )
        value = t.detach().contiguous().numpy()
        require(np.isfinite(value).all(), f"Nonfinite tensor {name}")
        record = json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":"))
        result.update(record.encode() + b"\n")
        result.update(memoryview(value).cast("B"))
    return result.hexdigest()


def fixed_buffers():
    """Exact CPU constants for the verified visual encoder used by training."""
    prefix = "bank.visual.encoder."
    # LVD-1689M stored the RoPE periods as BF16. The original loader casts
    # them back to FP32, and all 24 of its QKV masks are zero.
    values = {
        prefix
        + "rope_embed.periods": (100 ** (torch.arange(16.0) / 16)).bfloat16().float()
    }
    for i in range(24):
        values[prefix + f"blocks.{i}.attn.qkv.bias_mask"] = torch.zeros(3072)
    return values


def _encoder():
    """Import only the architecture. The external repo is never downloaded."""
    import importlib.util

    here = ROOT
    path = os.environ.get("DINOV3_SOURCE")
    if not path and (here / ".deps_dino/dinov3/hub/backbones.py").is_file():
        path = str(here / ".deps_dino")
    if path:
        path = str(Path(path).resolve(strict=True))
        require(
            (Path(path) / "dinov3/hub/backbones.py").is_file(),
            "DINOV3_SOURCE must point to the repository containing dinov3/",
        )
        sys.path.insert(0, path)
    try:
        spec = importlib.util.find_spec("dinov3")
        require(
            spec is not None and spec.origin,
            "Set DINOV3_SOURCE to the DINOv3 source tree",
        )
        root = Path(spec.origin).resolve().parent.parent
        if path:
            require(
                root == Path(path), "Another DINOv3 source tree is already imported"
            )
        manifest = here / "DINOv3.json"
        if manifest.is_file():
            for key, sha in json.loads(manifest.read_bytes())["files"].items():
                require(
                    hashlib.sha256((root / key).read_bytes()).hexdigest() == sha,
                    f"DINOv3 revision mismatch for {key}",
                )
        from dinov3.hub.backbones import dinov3_vitl16
    finally:
        if path:
            sys.path.remove(path)
    return dinov3_vitl16(pretrained=False)


def _network():
    from tools.precision_model import PoseModel

    # Preserve the frozen FP32 layout and GEMM dispatch of the visual encoder.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        return PoseModel(_encoder()).requires_grad_(True).eval()


def _unpack(payload):
    require(
        isinstance(payload, dict)
        and set(payload) == {"model", "vision_sha", "state_sha256"}
        and payload["vision_sha"] == VISION,
        "Invalid model provenance",
    )
    model = payload["model"]
    digest = tensor_digest(model)
    require(digest == payload["state_sha256"], "Inference tensor checksum mismatch")
    require(
        all(model[k].equal(v) for k, v in fixed_buffers().items()),
        "Unexpected encoder buffers",
    )
    return model, dict(state_sha256=digest, vision_sha=VISION)


@torch.inference_mode(False)
@torch.no_grad()
def load_model(checkpoint, device="cuda:0"):
    """Strict CPU verification and restoration. No optimizer or workspace lookup."""
    torch.backends.mha.set_fastpath_enabled(False)
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    require(torch.get_default_dtype() == torch.float32, "Use torch.float32 defaults")
    manifest = json.loads((ROOT / "MODEL.json").read_bytes())
    require(
        Path(checkpoint).stat().st_size == manifest["bytes"],
        "Weights do not match MODEL.json",
    )
    payload = torch.load(
        Path(checkpoint), map_location="cpu", weights_only=True, mmap=True
    )
    state, source = _unpack(payload)
    require(
        source == {key: manifest[key] for key in source},
        "Choose weights matching the bundled MODEL.json",
    )
    net = _network()
    require(
        sum(t.numel() for t in net.parameters()) == NUMEL
        and len(list(net.parameters())) == PARAMS,
        "Wrong architecture",
    )
    net.load_state_dict(state, strict=True)
    net.provenance = source
    return net.to(device)
