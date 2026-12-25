"""CPU-only, mesh-based CAD query sampling for V9.

The input is a triangle mesh in its native object frame. Both supported query
counts share one 8192-point proposal pool. Passing count=2048 yields exactly
the prefix of count=4096 for the same seed, geometry and policy. Never
interpolate a previously stored point set to create additional surface detail.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh

POOL = 8192
COUNTS = (2048, 4096)
MODES = ("area", "spread", "feature")


def load_mesh(stream):
    """Load an NPZ file or file-like object containing a single CAD mesh."""
    with np.load(stream, allow_pickle=False) as z:
        if not {"vertices", "faces"}.issubset(z.files):
            raise ValueError("Need the original triangles, not a point cache")
        v, f = z["vertices"], z["faces"]
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Invalid vertices")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or len(f) == 0
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Invalid triangle indices")
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def _creases(mesh, budget, rng, spacing):
    # Keep the first input vertex index for welded seams. A spatial ordering
    # of vertices would change the seeded edge draw when the CAD is rotated.
    v = np.asarray(mesh.vertices)
    _, first, inv = np.unique(v, axis=0, return_index=True, return_inverse=True)
    faces = first[inv.ravel()[mesh.faces]]
    adj, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
    normals = mesh.face_normals[adj]
    cos = np.abs(np.einsum("ij,ij->i", normals[:, 0], normals[:, 1]))
    strength = np.clip((np.degrees(np.arccos(cos.clip(0, 1))) - 22) / 48, 0, 1)
    weight = strength * np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    weight[mesh.area_faces[adj].min(1) <= 0] = 0
    if not weight.sum() > 0:
        return np.empty((0, 3)), np.empty(0, np.int64), np.empty(0)
    chosen = rng.choice(len(edges), budget, p=weight / weight.sum())
    ids = adj[chosen, rng.integers(2, size=budget)]
    a, b = v[edges[chosen]].transpose(1, 0, 2)
    c = v[faces[ids].sum(1) - edges[chosen].sum(1)]
    center = a + (b - a) * rng.uniform(0.01, 0.99, size=(budget, 1))
    # Stay inside a real face, near the shared edge with its own face normal.
    offset = c - center
    step = rng.uniform(0.035, 0.17, budget) * spacing
    fraction = np.minimum(0.2, step / np.maximum(np.linalg.norm(offset, axis=1), 1.0e-15))
    return center + offset * fraction[:, None], ids, strength[chosen]


def _saliency(points, normals, n_area, edge_strength):
    # Query an area-only reference. Crease oversampling should not by itself
    # turn a neighborhood into a high-curvature region.
    near = cKDTree(points[:n_area]).query(points, k=48, workers=1)[1]
    nearby = normals[near]
    alignment = np.einsum("ijk,ik->ij", nearby, normals)
    # sin²(angle) is insensitive to isolated normal flips. Keep the variation
    # bounded so that broad planar areas still participate in the fill.
    variation = np.clip(1 - alignment**2, 0, 1)
    curve = np.sqrt(0.5 * (variation[:, :12].mean(1) + variation.mean(1)))
    weights = 1 + 0.40 * curve
    weights[n_area:] += 0.35 * edge_strength
    return weights


def _select(points, normals, n_area, weights, spacing, count):
    # Greedy cover in a position/normal metric. A close point on the opposite
    # side of a thin wall is a poor substitute for the intended face.
    metric = np.column_stack((points, normals * (0.33 * spacing)))
    norm = np.einsum("ij,ij->i", metric, metric)
    nearest = np.full(len(metric), np.inf)
    work = np.empty_like(nearest)
    out = np.empty(count, dtype=np.int64)
    # Start at the first seeded area sample to avoid any fixed object axis.
    next_id = 0
    for j in range(count):
        if j:
            np.multiply(nearest, weights, out=work)
            end = len(work) if j % 4 == 3 else n_area
            next_id = int(work[:end].argmax())
            if work[next_id] <= 0:
                raise ValueError("Too few distinct surface candidates")
        out[j] = next_id
        np.einsum("ij,j->i", metric, metric[next_id], out=work)
        work *= -2
        work += norm
        work += norm[next_id]
        np.minimum(nearest, work, out=nearest)
        nearest[next_id] = 0
    return out


def sample_queries(mesh, count=4096, *, seed=90317, mode="feature", return_info=False):
    """Return points and face normals as [count,3] float32 arrays.

    'area' draws uniformly by triangle area. 'spread' selects spatially
    dispersed points from area candidates. 'feature' additionally uses
    two-scale normal variation and permits at most 25% of queries to come
    from samples on faces bordering noncoplanar edges. No pose, camera,
    object identifier, physical support direction or evaluation data is used.
    """
    if count not in COUNTS or mode not in MODES:
        raise ValueError("Expected count=2048 or 4096 and a supported mode")
    if (
        not isinstance(mesh, trimesh.Trimesh)
        or not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or not np.isfinite(mesh.area)
        or mesh.area <= 0
    ):
        raise ValueError("Need a finite triangle mesh of positive area")
    scale = float(np.linalg.norm(mesh.extents))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid mesh scale")
    rng = np.random.default_rng(seed)
    spacing = np.sqrt(mesh.area / COUNTS[0])
    # A common full draw makes area and spread comparable at both budgets.
    p, faces = trimesh.sample.sample_surface(mesh, POOL, seed=int(rng.integers(1, 2**31)))
    n_area = POOL
    strength = np.empty(0)
    if mode == "feature":
        ep, ef, strength = _creases(mesh, POOL // 4, rng, spacing)
        n_area = POOL - len(ef)
        p[n_area:], faces[n_area:] = ep, ef
    normals = np.asarray(mesh.face_normals)[faces]
    if (
        not np.isfinite(p).all()
        or not np.isfinite(normals).all()
        or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=2.0e-5)
    ):
        raise ValueError("Invalid source faces or normals")
    if mode == "area":
        selected = np.arange(count)
    else:
        x = (p - mesh.bounds.mean(0)) / scale
        weights = _saliency(x, normals, n_area, strength) if mode == "feature" else np.ones(POOL)
        selected = _select(x, normals, n_area, weights**2, spacing / scale, count)
    result = (p[selected].astype("f"), normals[selected].astype("f"))
    if return_info:
        return (
            *result,
            dict(face_id=faces[selected], proposal_id=selected, from_crease=selected >= n_area),
        )
    return result


