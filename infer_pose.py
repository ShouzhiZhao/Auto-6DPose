"""One segmented CAD instance, 1–8 calibrated cameras, 128 V11 pose slots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import ConvexHull, distance
from scipy.spatial.transform import Rotation
import torch
import trimesh

from tools.v11_state import require
from tools.v9_cad_sampling import sample_queries

FORMAT = "everypose.v11xtra.inference.1"
VISION = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
PARAMS, NUMEL, SLOTS = 1654, 853505529, 128
SIDES = (256, 384, 512, 768, 1024)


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
    """Exact CPU constants for the verified V11 visual encoder used by training."""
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


def _dino_constructor():
    """Import only the architecture. The external repo is never downloaded."""
    import importlib.util

    here = Path(__file__).resolve().parent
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
    return lambda: dinov3_vitl16(pretrained=False)


def _network():
    # Use the same layer factories and forward methods, but do not initialize
    # from training checkpoints. Bind the constructor privately, even if the
    # training modules have already been imported in the caller's interpreter.
    from pose6d.v11_visual import Visual
    from tools.v11_final_spec import layers
    from tools.v11f_assignment_objective import SupervisedPeaks
    from tools.v11f_roles_model import _local
    from tools.v11s_neural import NeuralPoseRanker
    from tools.v11t_model import TrainingModel
    from tools.v11t_precision import PrecisionRefiner

    class Encoder(Visual):
        __init__ = _local(Visual.__init__, load_dino=_dino_constructor())

    class Network(TrainingModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.bank = _local(layers, Visual=Encoder)(materialize=True)
            self.bank["initialization"]["queries"] = torch.nn.Embedding(64, 768)
            search = self.bank["local"]["search"]
            self.bank["local"]["search"] = SupervisedPeaks(
                chunk_size=search.chunk_size, sigma_floor=search.sigma_floor
            )
            self.ranker = NeuralPoseRanker()
            self.polisher = PrecisionRefiner()

        @torch.inference_mode()
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        # ATen uses the parameter flag to dispatch matmul on strided inputs
        # even inside inference_mode. Match the checkpoint's original GEMM
        # path, including the channel-last template feature projection.
        return Network().requires_grad_(True).eval()


def _unpack(payload):
    require(
        payload["vision_sha"] == VISION and type(payload["step"]) is int,
        "Invalid model provenance",
    )
    step = payload["step"]
    model = payload["model"]
    constants = fixed_buffers()
    if payload["format"] == FORMAT:
        digest = tensor_digest(model)
        require(digest == payload["state_sha256"], "Inference tensor checksum mismatch")
        stage = payload["stage"]
        require(
            all(model[k].equal(v) for k, v in constants.items()),
            "Unexpected encoder buffers",
        )
    else:
        cfg = payload["config"]
        require(
            payload["format"] == cfg["format"] == "v11t.precision.1"
            and cfg["proposal_slots"] == [64, 64]
            and cfg["params"] == cfg["trainable"] == NUMEL
            and cfg["vision_sha256"] == VISION
            and len(model) == PARAMS
            and model.keys().isdisjoint(constants),
            "Expected a complete V11u or V11xtra checkpoint",
        )
        stage = cfg["name"]
        model = {**model, **constants}
        digest = tensor_digest(model)
    require(
        (stage == "v11u_mix" and 59000 < step <= 68000)
        or (stage == "v11xtra" and 68000 < step <= 70200),
        "Invalid stage or step",
    )
    return model, dict(stage=stage, step=step, state_sha256=digest)


@torch.inference_mode(False)
@torch.no_grad()
def load_model(checkpoint, device="cuda:0"):
    """Strict CPU verification and restoration. No optimizer or workspace lookup."""
    torch.backends.mha.set_fastpath_enabled(False)
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    require(torch.get_default_dtype() == torch.float32, "Use torch.float32 defaults")
    payload = torch.load(
        Path(checkpoint), map_location="cpu", weights_only=True, mmap=True
    )
    state, source = _unpack(payload)
    expected = Path(__file__).resolve().with_name("MODEL.json")
    if expected.is_file():
        manifest = json.loads(expected.read_bytes())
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
    from tools.v11w_resident import stable_model

    return stable_model(net.to(device))


def _pose(matrix):
    T = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    require(
        np.isfinite(T).all()
        and np.allclose(T[3], [0, 0, 0, 1])
        and np.allclose(R.T @ R, np.eye(3), atol=1e-4)
        and abs(np.linalg.det(R) - 1.0) < 2e-4,
        "Expected a rigid 4x4 transform",
    )
    return T


def _group(info):
    """BOP models_info convention. Symmetry translations/offsets are in mm."""
    discrete, continuous = [np.eye(4)], []
    for value in info.get("symmetries_discrete", []):
        T = _pose(value).copy()
        T[:3, 3] *= 0.001
        discrete.append(T)
    for item in info.get("symmetries_continuous", []):
        axis, offset = (
            np.asarray(item[k], dtype=float).reshape(3) for k in ("axis", "offset")
        )
        require(
            np.isfinite([axis, offset]).all() and np.linalg.norm(axis) > 0,
            "Invalid symmetry axis",
        )
        n = int(np.ceil(np.pi / 0.01))
        angles = np.arange(n) * 2 * np.pi / n
        for R in Rotation.from_rotvec(
            (axis / np.linalg.norm(axis))[None] * angles[:, None]
        ).as_matrix():
            T = np.eye(4)
            T[:3, :3] = R
            pos = offset * 0.001
            T[:3, 3] = pos - R @ pos
            continuous.append(T)
    return np.asarray(
        [C @ D for D in discrete for C in (continuous or [np.eye(4)])], dtype="f"
    )


def _diameter(vertices):
    hull = vertices[ConvexHull(vertices).vertices]
    return max(
        distance.cdist(hull[i : i + 64], hull).max() for i in range(0, len(hull), 64)
    )


def _cad(info, root):
    from tools.v11orbit_catalog import check
    mesh = trimesh.load_mesh(check(root / info["mesh"]), process=False)
    scale = float(info.get("mesh_scale", 0.001))
    require(
        isinstance(mesh, trimesh.Trimesh)
        and not mesh.is_empty
        and np.isfinite(mesh.vertices).all()
        and np.isfinite(scale)
        and scale > 0,
        "Expected a finite triangle mesh and positive mesh_scale",
    )
    mesh.apply_scale(scale)
    meta = info.get("model_info", info)
    if isinstance(meta, str):
        meta = json.loads(check(root / meta).read_bytes())[str(info["obj_id"])]
    if "diameter_m" in info:
        d = float(info["diameter_m"])
    elif "diameter" in meta:
        d = float(meta["diameter"]) * 0.001
    else:
        d = _diameter(mesh.vertices)
    require(
        np.isfinite(d) and d > 0 and mesh.extents.max() <= d * 1.001,
        "Check CAD diameter/units",
    )
    points, normals = sample_queries(mesh, count=4096, seed=90317, mode="feature")
    group = _group(meta)
    cad = dict(
        points=points,
        normals=normals,
        vertices=np.asarray(mesh.vertices, dtype="f"),
        faces=np.asarray(mesh.faces, dtype="i8"),
        diameter=np.float32(d),
        symmetries=group,
        sym_valid=np.ones(len(group), dtype=bool),
    )
    if mesh.visual.kind == "vertex":
        cad["vertex_rgb"] = (
            np.asarray(mesh.visual.vertex_colors[:, :3], dtype="f") / 255.0
        )
    elif mesh.visual.kind == "texture":
        texture = getattr(mesh.visual.material, "image", None)
        if texture is None:
            texture = getattr(mesh.visual.material, "baseColorTexture", None)
        uv = mesh.visual.uv
        require(
            texture is not None
            and uv is not None
            and uv.shape == (len(mesh.vertices), 2)
            and np.isfinite(uv).all(),
            "Invalid mesh texture/UV map",
        )
        cad.update(
            uv_map=np.asarray(uv, dtype="f"),
            texture=np.asarray(texture.convert("RGB"), dtype="f")
            .transpose(2, 0, 1)
            .copy()
            / 255.0,
        )
    return cad


def _camera(root, view):
    values, scale = view["K"], 0.001
    if isinstance(values, str):
        values = json.loads((root / values).read_bytes())
        if "im_id" in view:
            values = values[str(view["im_id"])]
    if isinstance(values, dict):
        scale *= float(values.get("depth_scale", 1.0))
        if "fx" in values:
            values = [values[k] for k in ("fx", "fy", "cx", "cy")]
        else:
            values = values.get("cam_K", values.get("K"))
    v = np.asarray(values, dtype="f").ravel()
    if len(v) == 4:
        fx, fy, cx, cy = v
        v = np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype="f")
    K = v.reshape(3, 3)
    scale = float(view.get("depth_scale", scale))
    require(
        np.isfinite(K).all()
        and K[0, 0] > 0
        and K[1, 1] > 0
        and np.allclose(K[2], [0, 0, 1])
        and np.allclose([K[0, 1], K[1, 0]], 0)
        and np.isfinite(scale)
        and scale > 0,
        "Invalid intrinsics or depth scale",
    )
    return K, scale


def _crop(root, view, side, rgb_only):
    def read(key, mode=cv2.IMREAD_UNCHANGED):
        image = cv2.imread(str(root / view[key]), mode)
        require(image is not None, f"Cannot read {view[key]}")
        return image

    K, unit = _camera(root, view)
    rgb = cv2.cvtColor(read("rgb", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    label = read("mask")
    if label.ndim == 3:
        require(
            np.all(label[:, :, :3] == label[:, :, :1]),
            "Expected grayscale mask or integer labels",
        )
        label = label[:, :, 0]
    require(label.shape == rgb.shape[:2], "RGB/mask size mismatch")
    if "mask_id" in view:
        mask = label == int(view["mask_id"])
    else:
        require(
            len(np.unique(label[label != 0])) <= 1,
            "Specify mask_id for instance labels",
        )
        mask = label != 0
    mask = mask.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    require(w > 0 and h > 0, "Empty visible mask")
    s = side / (1.35 * max(w, h))
    c = (side - 1) * 0.5
    A = np.array(
        [
            [s, 0, c - s * (x + 0.5 * (w - 1))],
            [0, s, c - s * (y + 0.5 * (h - 1))],
            [0, 0, 1],
        ],
        dtype="f",
    )
    z = np.zeros_like(mask, dtype="f")
    if view.get("depth") and not rgb_only:
        raw = read("depth")
        require(
            raw.shape == mask.shape
            and raw.dtype in (np.uint16, np.float32, np.float64),
            "Depth must be aligned optical Z, uint16 or float",
        )
        z = raw.astype("f") * unit
        z[~np.isfinite(z) | (z <= 0)] = 0
        if raw.dtype == np.uint16:
            z[raw == 65535] = 0

    def warp(array, flag=cv2.INTER_NEAREST):
        return cv2.warpAffine(array, A[:2], (side, side), flags=flag)

    return dict(
        rgb=warp(rgb, cv2.INTER_LINEAR).transpose(2, 0, 1).astype("f") / 255.0,
        K=A @ K,
        image_to_crop=A,
        mask=warp(mask)[None].astype("f"),
        depth=warp(z)[None],
        pixel_valid=warp(np.ones_like(mask))[None].astype(bool),
    )


def prepare(manifest, device="cpu", side=384, *, rgb_only=False):
    """One mask per view, all representing the same instance. Optical Z is optional."""
    path = Path(manifest)
    info = json.loads(path.read_bytes())
    views = info["views"]
    require(side in SIDES and 1 <= len(views) <= 8, "Invalid crop size or view count")
    transforms = []
    for i, view in enumerate(views):
        require(i == 0 or "view_to_ref" in view, "Missing view_to_ref")
        transforms.append(_pose(view.get("view_to_ref", np.eye(4))))
    require(np.allclose(transforms[0], np.eye(4)), "First view must be the reference")
    rows = [_crop(path.parent, view, side, rgb_only) for view in views]
    inputs = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    inputs.update(
        view_to_ref=np.asarray(transforms, dtype="f"),
        view_valid=np.ones(len(views), bool),
    )
    if not (inputs["depth"] > 0.02).any():
        inputs.pop("depth")
        require(
            len(views) == 1
            or np.linalg.norm(inputs["view_to_ref"][:, :3, 3], axis=1).max() > 1e-6,
            "Multi-view RGB requires a translation baseline in metres",
        )
    inputs.update(_cad(info, path.parent))
    return {k: torch.as_tensor(v, device=device)[None] for k, v in inputs.items()}


def format_result(out, topk=SLOTS):
    """Sort valid proposals by learned rank. Keep the quality head separate."""
    require(1 <= topk <= SLOTS, "topk must be between 1 and 128")
    shapes = dict(
        R=(SLOTS, 3, 3),
        t=(SLOTS, 3),
        valid=(SLOTS,),
        ranking_logit=(SLOTS,),
        p_hit=(SLOTS,),
        score=(SLOTS,),
        bop25_mm_score=(SLOTS,),
        polish_accept=(SLOTS,),
    )
    for k, shape in shapes.items():
        require(tuple(out[k].shape) == shape, f"Bad output shape for {k}")
    a = {k: out[k].detach().cpu().numpy() for k in shapes}
    keep = np.flatnonzero(a["valid"])
    require(all(np.isfinite(v[keep]).all() for v in a.values()), "Nonfinite valid pose")
    order = keep[np.argsort(-a["ranking_logit"][keep], kind="stable")]
    if len(order):
        require(
            int(out["selected"]) == order[0], "Rank order differs from model selection"
        )
    candidates = [
        dict(
            slot=int(i),
            R=a["R"][i].tolist(),
            t_m=a["t"][i].tolist(),
            score=float(a["score"][i]),
            p_hit=float(a["p_hit"][i]),
            score_mm=float(a["bop25_mm_score"][i]),
            ranking_logit=float(a["ranking_logit"][i]),
            polished=bool(a["polish_accept"][i]),
        )
        for i in order[:topk]
    ]
    return dict(
        valid=bool(candidates),
        slots=SLOTS,
        valid_count=len(keep),
        best=candidates[0] if candidates else None,
        candidates=candidates,
    )


@torch.inference_mode()
def predict(net, x, topk=SLOTS, *, raw=None):
    require(
        not net.training and x["rgb"].is_cuda, "Inference requires CUDA and eval mode"
    )
    require(
        torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cudnn.allow_tf32
        and not torch.is_autocast_enabled(),
        "Use FP32 matmul and disable autocast",
    )
    with torch.cuda.device(x["rgb"].device):
        out = net(x)
    result = format_result(out, topk)
    if raw:
        keys = (
            "R",
            "t",
            "valid",
            "selected",
            "ranking_logit",
            "score",
            "p_hit",
            "bop25_mm_score",
            "polish_accept",
        )
        with Path(raw).open("xb") as stream:
            np.savez(stream, **{k: out[k].detach().cpu().numpy() for k in keys})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--side", type=int, choices=SIDES, default=384)
    p.add_argument("--rgb-only", action="store_true")
    p.add_argument("--topk", type=int, default=SLOTS)
    p.add_argument("--raw", type=Path, help="Save all 128 unfiltered slots in NPZ")
    p.add_argument(
        "--check",
        action="store_true",
        help="CPU: verify loading and optional input, no pose forward",
    )
    args = p.parse_args()
    if not 1 <= args.topk <= SLOTS:
        p.error("--topk must be between 1 and 128")
    device = torch.device("cpu" if args.check else args.device)
    if not args.check and (not args.input or device.type != "cuda"):
        p.error("Pose inference requires --input and a CUDA device")
    if args.check and args.raw:
        p.error("--raw requires inference")
    x = (
        prepare(args.input, device, args.side, rgb_only=args.rgb_only)
        if args.input
        else {}
    )
    net = load_model(args.checkpoint, device)
    if args.check:
        body = dict(
            parameters=sum(t.numel() for t in net.parameters()),
            state_tensors=len(net.state_dict()),
            input_shapes={k: list(v.shape) for k, v in x.items()},
        )
    else:
        body = predict(net, x, args.topk, raw=args.raw)
    doc = json.dumps(dict(model=net.provenance, **body), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            print(doc, file=stream)
    else:
        print(doc)


if __name__ == "__main__":
    main()
