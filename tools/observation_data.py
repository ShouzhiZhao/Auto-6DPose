"""Observation data."""
from __future__ import annotations
import cv2, numpy as np, torch
from .validation import require
from .cad_sampling import sample_queries
from .prepare_bop import crop_transform
from .cad_symmetry import symmetries
from .crop_size import DEFAULT_CROP_SIZE, validate_crop_size


def cad_entry(mesh, info, device):
    from .inference_cache import cad_entry as cached
    return cached(mesh,info,device,_sample_cad)


def _sample_cad(mesh, info, device):
    mesh = mesh.copy()
    mesh.apply_scale(0.001)
    points, normals = sample_queries(mesh, 4096, seed=90317, mode="feature")
    group = symmetries(info).astype("f")
    raw = dict(
        vertices=np.asarray(mesh.vertices, dtype="f"),
        faces=np.asarray(mesh.faces, dtype="i8"),
        points=points,
        normals=normals,
        diameter=np.float32(info["diameter"] * 0.001),
        symmetries=group,
        sym_valid=np.ones(len(group), dtype=np.bool_),
    )
    if getattr(mesh.visual, "kind", None) == "vertex":
        raw["vertex_rgb"] = (
            np.asarray(mesh.visual.vertex_colors[:, :3], dtype="f") / 255.0
        )
    if (
        mesh.visual.kind == "texture"
        and mesh.visual.uv is not None
        and getattr(mesh.visual.material, "image", None) is not None
    ):
        raw.update(
            uv_map=np.array(mesh.visual.uv, dtype="f"),
            texture=np.asarray(mesh.visual.material.image.convert("RGB"), dtype="f")
            .transpose(2, 0, 1)
            .copy()
            / 255,
        )
    return {k: torch.as_tensor(v, device=device)[None] for k, v in raw.items()}


def request(rgb, mask, depth, K, cad, device, rgbd, *, crop_size=DEFAULT_CROP_SIZE):
    require(mask.any(), "Empty mask")
    side = validate_crop_size(crop_size)
    A = crop_transform(mask.astype(np.uint8), side, 1.35)
    shape = (side, side)
    rgb_c = cv2.warpAffine(rgb, A[:2], shape, flags=cv2.INTER_LINEAR)
    mask_c = cv2.warpAffine(
        mask.astype(np.uint8), A[:2], shape, flags=cv2.INTER_NEAREST
    )
    depth_c = (
        cv2.warpAffine(depth, A[:2], shape, flags=cv2.INTER_NEAREST)
        if rgbd
        else np.zeros(shape, np.float32)
    )
    valid = cv2.warpAffine(
        np.ones_like(mask, dtype=np.uint8), A[:2], shape, flags=cv2.INTER_NEAREST
    )
    Kc = A @ K
    x = dict(
        rgb=torch.as_tensor(rgb_c.transpose(2, 0, 1)[None, None], device=device).float()
        / 255.0,
        mask=torch.as_tensor(mask_c[None, None, None], device=device).float(),
        K=torch.as_tensor(Kc[None, None], device=device).float(),
        depth=torch.as_tensor(depth_c[None, None, None], device=device).float(),
        pixel_valid=torch.as_tensor(valid[None, None, None], device=device).bool(),
        view_valid=torch.ones((1, 1), device=device, dtype=torch.bool),
        view_to_ref=torch.eye(4, device=device)[None, None],
        image_to_crop=torch.as_tensor(A, device=device)[None, None],
        **cad,
    )
    return x
