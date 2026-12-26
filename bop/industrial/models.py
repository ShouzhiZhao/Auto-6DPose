"""CPU-only industrial source meshes, in BOP millimetres for val and test.

Do not centre, repair or rescale the meshes here. The pose input adapter will
convert to metres for the network. Do not manufacture a texture for bare CADs.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import trimesh

from .images import ROOT, check

# Published model archive checksums. Other ZIPs and evaluation meshes are not inputs.
SOURCES = {
    "ipd": "e7435057b48c66faf3a10353a7ae0bffd63ec6351a422d2c97d4ca4b7e6b797a",
    "itoddmv": "d6ebed606da6c1ec5d3b648567d13578bc26410344ae0ff6e4d80c272e0ea499",
    "xyzibd": "5ca56d98177c1ec3d083de661449dd0f532554a7af61fb18524730d2a6da7fc9",
}


def _check(mesh, info):
    check(
        isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) > 0 and len(mesh.faces) > 0,
        "Missing triangle mesh",
    )
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    check(
        np.isfinite(v).all()
        and f.shape[1:] == (3,)
        and f.min() >= 0
        and f.max() < len(v)
        and np.isfinite(mesh.area)
        and mesh.area > 0,
        "Invalid triangle mesh",
    )
    d = float(info["diameter"])
    span = mesh.extents
    check(
        np.isfinite(d) and 0 < max(span) <= 1.02 * d and d <= 1.02 * np.linalg.norm(span),
        "Invalid dimensions or mismatch between mm and m",
    )
    # The official PLY and metadata can refer to slightly different geometry.
    # Detect gross scale disagreements, then record exact deviations in audit().
    extent = np.asarray([info[f"size_{k}"] for k in "xyz"])
    check(
        np.isfinite(extent).all() and (extent > 0).all() and np.max(np.abs(span - extent)) <= 0.05 * d,
        "Invalid metric size",
    )
    for entry in info.get("symmetries_discrete", []):
        M = np.asarray(entry, dtype=float).reshape(4, 4)
        R = M[:3, :3]
        check(
            np.isfinite(M).all()
            and np.allclose(M[3], [0, 0, 0, 1])
            and np.allclose(R.T @ R, np.eye(3), atol=1e-3)
            and abs(np.linalg.det(R) - 1) < 1e-3,
            "Invalid discrete symmetry",
        )
    for entry in info.get("symmetries_continuous", []):
        axis, offset = [np.asarray(entry[k], dtype=float) for k in ("axis", "offset")]
        check(
            axis.shape == offset.shape == (3,)
            and np.isfinite([axis, offset]).all()
            and abs(np.linalg.norm(axis) - 1) < 1e-3,
            "Invalid continuous symmetry",
        )
    # Do not request mesh.visual.vertex_colors on a blank CAD. Trimesh
    # would synthesise defaults that could later be mistaken for observations.
    if mesh.visual.kind == "texture":
        uv = np.asarray(mesh.visual.uv)
        check(
            uv.shape == (len(v), 2)
            and np.isfinite(uv).all()
            and getattr(mesh.visual.material, "image", None) is not None,
            "Missing texture",
        )
    elif mesh.visual.kind == "vertex":
        color = np.asarray(mesh.visual.vertex_colors)
        check(
            color.shape in ((len(v), 3), (len(v), 4)) and np.isfinite(color).all(),
            "Invalid vertex colours",
        )
    else:
        check(mesh.visual.kind is None, "Unsupported CAD appearance")


def _read(data):
    result = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        records = [r for r in z.namelist() if r.startswith("models/") and not r.endswith("/")]
        check(len(set(records)) == len(records), "Ambiguous source mesh path")
        meta = json.loads(z.read("models/models_info.json"))
        check(
            meta and all(k.isdecimal() and str(int(k)) == k for k in meta),
            "Invalid object identifier",
        )
        expected = {f"models/obj_{int(k):06d}.ply" for k in meta}
        check(
            expected == {k for k in records if k.lower().endswith(".ply")},
            "Incomplete model set",
        )
        # The three current archives have no textures. A PLY with a texture
        # filename must resolve within the source-model directory only.
        resources = {
            k[7:]: z.read(k)
            for k in records
            if k.lower().endswith((".png", ".jpg", ".jpeg")) and k.count("/") == 1
        }
        for oid in sorted(map(int, meta)):
            name = f"models/obj_{oid:06d}.ply"
            blob = z.read(name)
            mesh = trimesh.load(
                io.BytesIO(blob),
                file_type="ply",
                process=False,
                resolver=trimesh.resolvers.ZipResolver(resources),
            )
            info = meta[str(oid)]
            _check(mesh, info)
            result[oid] = (mesh, info)
    return result


def meshes(ds: str, *, root=ROOT) -> dict[int, tuple[trimesh.Trimesh, dict]]:
    """Load the shared val/test CADs without processing, including IPD object 0."""
    check(ds in SOURCES, "Unknown industrial dataset")
    path = Path(root) / "archives" / ds / f"{ds}_models.zip"
    check(0 < path.stat().st_size <= 32 << 20, "Unexpected model archive size")
    payload = path.read_bytes()
    check(hashlib.sha256(payload).hexdigest() == SOURCES[ds], "Unverified model archive")
    return _read(payload)
