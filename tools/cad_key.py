import hashlib
import numpy as np


def appearance_key(mesh):
    """Bind synthetic trials to decoded geometry and appearance, independent of names, paths and CAD IDs."""
    h = hashlib.sha256()

    def add(array, dtype):
        a = np.ascontiguousarray(array, dtype=dtype)
        h.update(np.array(a.shape, dtype="<i8").tobytes())
        h.update(a.tobytes())

    add(mesh.vertices, "<f8")
    add(mesh.faces, "<i8")
    mode = mesh.visual.kind
    h.update(str(mode).encode())
    if (
        mode == "texture"
        and mesh.visual.uv is not None
        and getattr(mesh.visual.material, "image", None) is not None
    ):
        add(mesh.visual.uv, "<f8")
        add(mesh.visual.material.image, "u1")
    elif mode == "vertex":
        add(mesh.visual.vertex_colors, "u1")
    return h.hexdigest()
