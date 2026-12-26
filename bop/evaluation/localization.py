"""Optional CUDA replay for the public Classic BOP19 targets.

Uses the SDK rasterizer and shared BOP symmetry definition. The official
toolkit renderer remains available via --renderer vispy or cpp.
"""

from collections import defaultdict
import csv
import json

import cv2
import numpy as np
import torch
import trimesh
from bop_toolkit_lib.misc import get_symmetry_transformations
from pose6d.rendering import raster, project


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def symmetries(info):
    result = []
    for transform in get_symmetry_transformations(info, 0.01):
        pose = np.eye(4)
        pose[:3, :3] = transform["R"]
        pose[:3, 3] = np.asarray(transform["t"]).reshape(3)
        result.append(pose)
    return result


def vsd_errors(scene, gt, est, diameter, delta):
    valid = (gt > 0) & ((scene == 0) | ((gt - scene) <= delta))
    actual = (est > 0) & ((scene == 0) | (est - scene <= delta) | valid)
    union = (actual | valid).flatten(1).sum(-1)
    error = ((gt - est).abs() / diameter).masked_fill(~(actual & valid), 1.0)
    scale = torch.arange(1, 11, device=scene.device, dtype=torch.float32) / 20
    correct = (error[:, None] < scale[:, None, None]).sum((-2, -1), dtype=torch.int32)
    return 1.0 - correct.double() / union.clamp_min(1)[:, None].double()


def match(cost, limits):
    # costs[p,g,m] pose predictions already in descending score order
    m = cost.shape[2]
    if not cost.shape[0]:
        return torch.zeros(m, device=cost.device)
    used = torch.zeros((cost.shape[1], m), device=cost.device, dtype=torch.bool)
    steps = torch.arange(m, device=cost.device)
    for row in cost:
        values, ids = row.masked_fill(used, torch.inf).min(0)
        used[ids, steps] |= values < limits
    return used.sum(0)


def error_table(mesh, poses, S, K, d, scene, n_gt, delta):
    V, F = mesh
    R, t = poses
    n_pred = len(R) - n_gt
    # gt then hypotheses, all distances in mm
    xyz = project(V.float(), R, t, K.expand(len(R), -1, -1))
    require((xyz[:, :, 2] > 0).all(), "Unsupported near-plane geometry")
    height, width = scene.shape
    z = raster(xyz, F, max(height, width))[0][:, :height, :width]
    v, u = torch.meshgrid(
        torch.arange(height, device=R.device),
        torch.arange(width, device=R.device),
        indexing="ij",
    )
    rays = (1.0 + ((u - K[0, 2]) / K[0, 0]).square() + ((v - K[1, 2]) / K[1, 1]).square()).sqrt()
    dist = z * rays
    obs = scene * rays
    coords = t[:, :2] / t[:, 2:]
    overlap = torch.cdist(coords[n_gt:], coords[:n_gt]) < 0.5 * d * (
        1 / t[n_gt:, 2, None] + 1 / t[None, :n_gt, 2]
    )
    vsd = torch.ones((n_pred, n_gt, 10), device=R.device, dtype=torch.float64)
    for pairs in torch.nonzero(overlap).split(12):
        if not len(pairs):
            continue
        a, b = pairs.T
        vsd[a, b] = vsd_errors(obs[None], dist[b], dist[n_gt + a], d, delta)
    V = V.double()
    P = V @ R.double().mT + t.double()[:, None]

    def proj(Q):
        uv = Q @ K.double().T
        return uv[..., :2] / uv[..., 2:]

    uv = proj(P[n_gt:])
    dim = min(32, max(1, 1800000 // (len(V) * max(n_gt, n_pred))))
    mssd = torch.full((n_pred, n_gt), torch.inf, device=R.device, dtype=torch.float64)
    mspd = mssd.clone()
    for block in S.split(dim):
        Q = V @ block[:, :3, :3].mT + block[:, None, :3, 3]
        G = Q[None] @ R[:n_gt, None].double().mT + t[:n_gt, None, None].double()
        gt = proj(G)
        for a in range(n_pred):
            mssd[a] = torch.minimum(mssd[a], (G - P[n_gt + a]).norm(dim=-1).amax(-1).amin(-1))
            mspd[a] = torch.minimum(mspd[a], (gt - uv[a]).norm(dim=-1).amax(-1).amin(-1))
    rel = mssd / d
    px = mspd * (640.0 / width)
    expand = lambda x: x[:, :, None].expand(-1, -1, 10)
    e = torch.cat(
        [
            expand(rel),
            expand(px),
            vsd.repeat_interleave(10, -1),
        ],
        2,
    )
    regular = torch.arange(1, 11, device=t.device, dtype=torch.float64)
    limits = torch.cat([regular / 20, regular * 5, (regular / 20).repeat(10)])
    return match(e, limits)


@torch.inference_mode()
def evaluate(folder, src, ds):
    dev = torch.device("cuda:0")
    target = read(folder / "test_targets_bop19.json")
    model_info = read(folder / "models_eval/models_info.json")
    rows = defaultdict(list)
    with src.open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ["scene_id", "im_id", "obj_id"])
            rows[key].append(r)
    models = {}
    scenes = {}
    stats = torch.zeros(120, device=dev, dtype=torch.float64)
    goal = 0
    delta = 5.0 if ds == "itodd" else 15.0
    for n, group in enumerate(target):
        s, i, o, k = [group[key] for key in ("scene_id", "im_id", "obj_id", "inst_count")]
        picks = sorted(rows[(s, i, o)], key=lambda r: float(r["score"]), reverse=True)[:k]
        goal += k
        if not picks:
            continue
        if o not in models:
            raw = trimesh.load(folder / f"models_eval/obj_{o:06d}.ply", process=False)
            v = torch.tensor(np.asarray(raw.vertices), device=dev, dtype=torch.float64)
            f = torch.tensor(np.asarray(raw.faces), device=dev, dtype=torch.int32)
            S = torch.tensor(
                np.asarray(symmetries(model_info[str(o)])),
                device=dev,
                dtype=torch.float64,
            )
            models[o] = ((v, f), S, float(model_info[str(o)]["diameter"]))
        mesh, S, diameter = models[o]
        parent = folder / ("test_primesense" if ds in ("tless", "hb") else "test") / f"{s:06d}"
        if s not in scenes:
            scenes[s] = [
                read(parent / f"{name}.json")
                for name in ["scene_camera", "scene_gt", "scene_gt_info"]
            ]
        cam, gt, info = (q[str(i)] for q in scenes[s])
        selected = sorted(
            (j for j, a in enumerate(gt) if a["obj_id"] == o),
            key=lambda j: info[j]["visib_fract"],
            reverse=True,
        )[:k]
        require(len(selected) == k, "Missing target")
        G = [gt[j] for j in sorted(selected)]

        def tensor(a):
            return torch.tensor(a, device=dev, dtype=torch.float32)

        R = tensor(
            [g["cam_R_m2c"] for g in G] + [[float(t) for t in r["R"].split()] for r in picks]
        ).reshape(-1, 3, 3)
        t = tensor(
            [g["cam_t_m2c"] for g in G] + [[float(t) for t in r["t"].split()] for r in picks]
        )
        K = tensor(cam["cam_K"]).reshape(3, 3)
        path = parent / f"depth/{i:06d}.png"
        z = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        require(z is not None and z.dtype == np.uint16, "Invalid sensor")
        scene = torch.from_numpy(z.astype("f")).to(dev) * float(cam["depth_scale"])
        hits = error_table(mesh, (R, t), S, K, diameter, scene, k, delta)
        stats += hits
        if n % 200 == 0:
            print("AR", ds, n, len(target), flush=True)

    mssd, mspd, vsd = [
        float(values.mean() / goal) for values in (stats[:10], stats[10:20], stats[20:])
    ]
    return {
        "bop19_average_recall_mssd": mssd,
        "bop19_average_recall_mspd": mspd,
        "bop19_average_recall_vsd": vsd,
        "bop19_average_recall": (mssd + mspd + vsd) / 3,
    }
