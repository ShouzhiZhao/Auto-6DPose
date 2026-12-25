"""V11-F CAD rendering. No test images or pose labels supply template colours."""

import ctypes
import fcntl
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

import torch
from torch.nn import functional as F


@lru_cache(maxsize=4)
def _kernel(arch):
    source = Path(__file__).with_name("v11f_raster.cu")
    stamp = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    folder = Path(tempfile.gettempdir()) / f"zero6d-v11f-kernels-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if (
        folder.is_symlink()
        or folder.stat().st_uid != os.getuid()
        or folder.stat().st_mode & 0o077
    ):
        raise RuntimeError("Unexpected kernel cache")
    lib = folder / f"{stamp}-{arch}.so"
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.is_file():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                obj = Path(tmp) / "raster.so"
                subprocess.run(
                    [
                        os.environ.get("NVCC", "nvcc"),
                        "-O3",
                        "-arch=sm_" + arch,
                        "-shared",
                        "-Xcompiler=-fPIC",
                        "-cudart=shared",
                        str(source),
                        "-o",
                        str(obj),
                    ],
                    check=True,
                )
                os.replace(obj, lib)
    fn = ctypes.CDLL(str(lib)).v11_render
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def project(points, R, t, K):
    cam = points.float() @ R.float().mT + t.float()[:, None]
    px = cam @ K.float().mT
    return torch.cat(
        [px[..., :2] / cam[..., 2:].clamp_min(1e-6), cam[..., 2:]], -1
    ).contiguous()


@torch.no_grad()
def raster(xyz, faces, side):
    xyz = xyz.contiguous()
    faces = faces.int().contiguous()
    if (
        not xyz.is_cuda
        or faces.device != xyz.device
        or xyz.dtype != torch.float32
        or xyz.ndim != 3
        or xyz.shape[2] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not 0 < len(faces) < 2**31
        or not 0 < len(xyz) < 65536
        or not 0 < side <= 2048
    ):
        raise ValueError("Bad mesh or projection")
    buf = torch.full(
        (len(xyz), side, side), 0x7FFFFFFFFFFFFFFF, device=xyz.device, dtype=torch.int64
    )
    with torch.cuda.device(xyz.device):
        arch = "".join(map(str, torch.cuda.get_device_capability(xyz.device)))
        rc = _kernel(arch)(
            xyz.data_ptr(),
            faces.data_ptr(),
            buf.data_ptr(),
            xyz.shape[1],
            len(faces),
            len(xyz),
            side,
            torch.cuda.current_stream(xyz.device).cuda_stream,
        )
    if rc:
        raise RuntimeError(f"CAD depth kernel failed ({rc})")
    z = (buf >> 32).int().view(torch.float32)
    return torch.where(z.isfinite(), z, 0.0), buf.int()


@torch.no_grad()
def render_poses(x, R, t, side=96):
    """Return H x V x side x side optical z in metres. A zero marks empty pixels."""
    with torch.autocast("cuda", enabled=False):
        rig = x["view_to_ref"][0].float()
        inv = rig[:, :3, :3].mT
        cam = inv[None] @ R.float()[:, None]
        shift = (
            inv[None]
            @ (t.float()[:, None] - rig[:, None, :3, 3].transpose(0, 1))[..., None]
        ).squeeze(-1)
        K = x["K"][0].float().clone()
        K[:, :2] *= side / x["rgb"].shape[-1]
        K[:, :2, 2] += 0.5 * (side / x["rgb"].shape[-1] - 1)
        h, v = cam.shape[:2]
        mats = K[None].expand(h, -1, -1, -1).reshape(-1, 3, 3)
        num = max(1, 4000000 // x["vertices"].shape[1])
        out = []
        for j in range(0, h * v, num):
            xyz = project(
                x["vertices"][0],
                cam.reshape(-1, 3, 3)[j : j + num],
                shift.reshape(-1, 3)[j : j + num],
                mats[j : j + num],
            )
            out.append(raster(xyz, x["faces"][0], side)[0])
        return torch.cat(out).reshape(h, v, side, side)


def barycentric(xyz, triangles, u, v):
    """Perspective-correct barycentric weights for screen-space interpolation."""
    a, b, c = xyz.unbind(-2)
    ba = b - a
    ca = c - a
    dx = u - a[..., 0]
    dy = v - a[..., 1]
    det = ba[..., 0] * ca[..., 1] - ba[..., 1] * ca[..., 0]
    det = torch.where(det.abs() > 1e-10, det, torch.ones_like(det))
    pb = (dx * ca[..., 1] - dy * ca[..., 0]) / det
    pc = (dy * ba[..., 0] - dx * ba[..., 1]) / det
    weights = torch.stack([1 - pb - pc, pb, pc], -1).clamp(0, 1) / xyz[
        ..., 2
    ].clamp_min(1e-6)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)


def _color(x, tri, w):
    if "uv_map" in x and "texture" in x:
        uv = (x["uv_map"][0][tri].float() * w[..., None]).sum(-2)
        # OBJ bottom-left convention, preserving the 0/1 texture boundary.
        uv = torch.where((uv < 0) | (uv > 1), uv.remainder(1), uv)
        grid = torch.stack((2 * uv[..., 0] - 1, 1 - 2 * uv[..., 1]), -1)
        return F.grid_sample(
            x["texture"].float(),
            grid.view(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[0, :3, :, 0].mT.reshape(*uv.shape[:-1], 3)
    return (x["vertex_rgb"][0][tri].float() * w[..., None]).sum(-2)


@torch.no_grad()
def templates(x, training, side=160, phase=0, drop_color=False):
    """Twelve icosahedral views. Train with one member of each of four triplets."""
    with torch.autocast("cuda", enabled=False):
        vertices = x["vertices"][0].float()
        faces = x["faces"][0].long()
        points = x["points"][0].float()
        d = x["diameter"][0].float().clamp_min(1e-6)
        g = (1 + math.sqrt(5)) / 2
        dirs = points.new_tensor([[0.0, j, k * g] for j in (-1, 1) for k in (-1, 1)])
        directions = torch.stack([dirs.roll(i, -1) for i in range(3)], 1)
        if training:
            i = torch.arange(4, device=points.device)
            directions = directions[i, (i + phase) % 3]
        z = F.normalize(directions.reshape(-1, 3), dim=1)
        right = F.normalize(torch.stack([z[:, 2], z[:, 2] * 0, -z[:, 0]], 1), dim=1)
        R = torch.stack([right, torch.linalg.cross(z, right), z], 1)
        center = 0.5 * (vertices.amax(0) + vertices.amin(0))
        t = -(R @ center)
        t[:, 2] += 2.8 * d
        K = points.new_tensor(
            [
                [2.05 * side, 0.0, (side - 1) / 2],
                [0.0, 2.05 * side, (side - 1) / 2],
                [0.0, 0.0, 1.0],
            ]
        )
        xyz = project(vertices, R, t, K)
        zbuf, ids = raster(xyz, faces, side)
        fg = ids >= 0
        tri = faces[ids.clamp_min(0)]
        b = torch.arange(len(z), device=z.device)
        uvz = project(points, R, t, K)
        uv = uvz[..., :2]
        u, v = uv.round().long().clamp(0, side - 1).unbind(-1)
        err = (zbuf[b[:, None], v, u] - uvz[..., 2]).abs()
        live = (
            (err < 0.012 * d)
            & (uv >= 0).all(-1)
            & (uv < side).all(-1)
            & (zbuf[b[:, None], v, u] > 0)
        )
        normal = F.normalize(
            torch.linalg.cross(
                vertices[faces[:, 1]] - vertices[faces[:, 0]],
                vertices[faces[:, 2]] - vertices[faces[:, 0]],
            ),
            dim=-1,
        )
        light = F.normalize(points.new_tensor([-0.45, -0.6, -1.0]), dim=-1)
        shading = (normal @ (R.mT @ light).mT).abs().mT
        val = shading[b[:, None, None], ids.clamp_min(0)]
        yy, xx = torch.meshgrid(
            torch.arange(side, device=z.device),
            torch.arange(side, device=z.device),
            indexing="ij",
        )
        local = xyz[b[:, None, None, None], tri]
        weights = barycentric(local, tri, xx, yy)
        has_rgb = (
            "vertex_rgb" in x or ("uv_map" in x and "texture" in x)
        ) and not drop_color
        prgb = torch.zeros_like(points)
        valid = torch.zeros_like(points[:, :1])
        if has_rgb:
            base = _color(x, tri, weights).clamp(0, 1)
            # Select the most front-facing visible surface, closest first in depth.
            facing = (x["normals"][0].float() @ z.mT).abs().mT
            best = (facing - err / d * 30).masked_fill(~live, -1e6).argmax(0)
            a = torch.arange(len(points), device=z.device)
            pt_tri = tri[best, v[best, a], u[best, a]]
            pw = barycentric(
                xyz[best[:, None], pt_tri], pt_tri, uv[best, a, 0], uv[best, a, 1]
            )
            valid = live.any(0).float()[:, None]
            prgb = _color(x, pt_tri, pw).clamp(0, 1) * valid
        else:
            base = 0.84
        image = torch.where(fg[..., None], base * (0.35 + 0.65 * val[..., None]), 0.36)
        return dict(
            rgb=image.expand(-1, -1, -1, 3).permute(0, 3, 1, 2).contiguous(),
            uv=uv,
            R=R,
            visible=live,
            face=ids,
            weights=weights.masked_fill(~fg[..., None], 0.0),
            z=zbuf,
            point_rgb=prgb[None],
            rgb_valid=valid[None],
        )
