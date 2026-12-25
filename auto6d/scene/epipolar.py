"""Sub-pixel refinement of camera motion using RGB evidence only."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .tracks import project_rotation


def describe(view):

    K, img = view.K, view.rgb
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    features = cv2.SIFT_create(nfeatures=950, contrastThreshold=0.015)
    pts, d = features.detectAndCompute(gray, None)
    if d is None:
        return np.empty((0, 3)), np.empty((0, 128), dtype="f"), 0.0
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1.0))
    u = np.array([p.pt for p in pts], float)
    q = np.column_stack([u, np.ones(len(u))]) @ np.linalg.inv(K).T
    return q, d, 0.0


def edges(query, store):
    a, b = query
    x, A, _ = store[a]
    y, B, _ = store[b]
    if min(len(A), len(B)) < 4:
        return (query, np.empty((0, 6), float))
    nn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(A, B, k=2)
    used = set()
    both = []
    for d, r in sorted(nn, key=lambda q: q[0].distance):
        if d.distance > 0.70 or d.distance > 0.766 * r.distance:
            continue
        if d.trainIdx in used:
            continue
        used.add(d.trainIdx)
        both.append((d.queryIdx, d.trainIdx))
    if len(both) < 10:
        return query, np.empty((0, 6), float)
    ix, iy = np.asarray(both).T
    return query, np.column_stack([x[ix], y[iy]])[:220]


def request(v):
    confidence = v["confidence"]
    E = v["E"]
    B = v["B"]
    camera = -np.einsum("vji,vj->vi", E, B)
    center = np.median(v["C"][:10, 0], axis=0)
    center = E[0].T @ (center - B[0])
    R = camera - center
    direction = R / np.maximum(1, np.linalg.norm(R, axis=1))[:, None]
    sep = np.linalg.norm(direction[:, None] - direction, axis=2)
    rot = np.linalg.norm(E[:, None] - E, axis=(2, 3))
    distance = sep + 0.14 * rot
    pool = set()
    for i in range(len(E)):
        for j in np.argsort(np.abs(distance[i] - 0.12) + 0.06 * (1 - confidence))[:6]:
            if j != i and 0.022 < sep[i, j] < 0.72:
                pool.add(tuple(sorted([v["keys"][i], v["keys"][j]])))
        for j in np.argsort(np.abs(distance[i] - 0.35) + 0.05 * (1 - confidence))[:4]:
            if j != i and 0.04 < sep[i, j] < 0.60:
                pool.add(tuple(sorted([v["keys"][i], v["keys"][j]])))
    return pool


def pairwise(T, Q, first, second, directions, pivot, scale):
    # T are the rotations world -> camera, Q the pivot position in each camera.
    rel = T[second] @ T[first].transpose(0, 2, 1)
    p = np.einsum("nij,nj->ni", rel, Q[first])
    trans = Q[second] - p
    a = np.einsum("nij,nkj->nki", rel, directions[:, :, :3])
    b = directions[:, :, 3:]
    u = np.cross(a, b)
    e = np.einsum("nki,ni->nk", u, trans)
    grad = np.cross(b, trans[:, None])
    g1 = grad @ rel
    g2 = np.cross(trans[:, None], a)
    factor = 1.0 / np.maximum(
        3, np.sqrt((g1[:, :, :2] ** 2 + g2[:, :, :2] ** 2).sum(-1))
    )
    r = np.cross(a, grad) - np.cross(p[:, None], u)
    jac = np.concatenate([r, u * scale], -1) * factor[:, :, None]
    back = np.concatenate([jac[:, :, :3] @ rel, jac[:, :, 3:] @ rel], -1)
    return np.concatenate([-back, jac], -1), -e * factor


def align(x, pairs):
    frame = {k: j for j, k in enumerate(x["keys"])}
    E = x["E"]
    B = x["B"]
    n = len(E)
    d = np.median(x["diam"])
    init_R = x["R"]
    init_C = x["C"]
    centre = np.einsum("ij,nj->ni", E[0].T, init_C[:, 0] - B[0])
    pivot = np.median(centre[:10], axis=0)
    B0 = B + E @ pivot
    mapping = []
    for (a, b), uv in pairs.items():
        if a not in frame or b not in frame or len(uv) < 18:
            continue
        i, j = frame[a], frame[b]
        if np.linalg.norm(E[i].T @ B0[i] - E[j].T @ B0[j]) < 0.16 * d:
            continue
        mapping.append((i, j, uv[:90]))
    if len(mapping) < max(2, n - 2):
        return x, {}
    i, j, pts = zip(*mapping)
    i = np.array(i)
    j = np.array(j)
    dirs = np.zeros((len(i), 90, 6))
    active = np.zeros((len(i), 90), float)
    for k, p in enumerate(pts):
        dirs[k, : len(p)] = p
        active[k, : len(p)] = 1
    oi = 6 * i[:, None] + np.arange(6)
    oj = 6 * j[:, None] + np.arange(6)
    ids = np.column_stack([oi, oj])
    A = E.copy()
    C = B0.copy()
    h0, b0 = pairwise(A, C, i, j, dirs, pivot, d)
    live = (abs(b0) < 0.0065) & (active > 0)
    active *= (live.sum(1) >= np.maximum(12, 0.4 * active.sum(1)))[:, None]
    if active.sum() < 180:
        return x, {}
    valid = active > 0
    H0 = np.tile(np.array([0.011, 0.011, 0.011, 0.017, 0.017, 0.027]), n)
    for bandwidth in [0.004, 0.0027, 0.00185, 0.0013, 0.0010]:
        H, b = pairwise(A, C, i, j, dirs, pivot, d)
        weight = active / (1.0 + (b / bandwidth) ** 2) ** 1.5
        J = H.transpose(0, 2, 1) * weight[:, None]
        # Equivalent of 2–4 independent CAD anchors per camera. The unobservable
        # scene origin, global rotation and scale are retained by the prior.
        M = np.zeros((6 * n, 6 * n))
        g = np.zeros(6 * n)
        np.add.at(M, (ids[:, :, None], ids[:, None, :]), J @ H)
        np.add.at(g, ids, np.einsum("nij,nj->ni", J, b))
        prior = np.column_stack(
            [Rotation.from_matrix(E @ A.transpose(0, 2, 1)).as_rotvec(), (B0 - C) / d]
        ).ravel()
        lam = (0.0035 / H0) ** 2
        dx = np.linalg.solve(M + np.diag(lam), g + prior * lam).reshape(n, 6)
        scale = 0.88 / np.maximum.reduce(
            [
                np.ones(n),
                np.linalg.norm(dx[:, :3], axis=1) / 0.014,
                np.linalg.norm(dx[:, 3:], axis=1) / 0.024,
            ]
        )
        delta = dx * scale[:, None]
        A = Rotation.from_rotvec(delta[:, :3]).as_matrix() @ A
        C += delta[:, 3:] * d
    _, post = pairwise(A, C, i, j, dirs, pivot, d)

    def err(r):
        return float(np.median(abs(r[valid])))

    change = (C - B0) / d
    q = err(b0)
    u = err(post)
    if u > 0.93 * q or u > 0.0048:
        return x, dict(before=q, after=u, gain=0.0)
    alpha = np.clip(1.0 - u / max(q, 0.0001), 0.0, 0.79) * np.clip(
        (0.0046 - u) / 0.0025, 0.0, 1.0
    )
    A = project_rotation(E + alpha * (A - E))
    C = B0 + alpha * (C - B0)
    same = np.clip(x["votes"], 0.0, 1.0) ** 1.55
    centre_world = centre - pivot
    P = (centre_world @ A.transpose(0, 2, 1)).transpose(1, 0, 2) + C
    obs = x["obs"]
    # Triangulate the centre by projecting away the noisy distance component.
    length = x["diam"]
    good = np.clip(x["after"][..., 0] / 0.6, 0.23, 1)
    for _ in range(4):
        ray = obs / np.maximum(1, np.linalg.norm(obs, axis=-1, keepdims=True))
        H = np.eye(3) - 0.968 * ray[..., None] * ray[..., None, :]
        off = obs - P
        g = (H @ off[..., None])[..., 0]
        w = (
            same
            * good
            / (1.0 + (np.linalg.norm(g, axis=-1) / (0.021 * length[:, None])) ** 2)
        )
        L = np.swapaxes(A, -1, -2)[None] * w[:, :, None, None]
        M = (L @ H @ A[None]).sum(1)
        b = (L @ g[..., None]).sum(1)
        update = np.linalg.solve(M + 0.006 * np.eye(3), b)[..., 0]
        l = np.minimum(
            1.0, 0.012 * length / np.maximum(0.001, np.linalg.norm(update, axis=1))
        )
        centre_world += update * l[:, None] * 0.65
        P = (centre_world @ A.transpose(0, 2, 1)).transpose(1, 0, 2) + C
    R = A[None] @ E[None].transpose(0, 1, 3, 2) @ init_R
    strength = np.clip(same.sum(1) / 1.5, 0, 1) * np.clip(alpha * 1.6, 0.15, 0.87)
    clip = np.clip(
        0.046 * length[:, None] / np.maximum(np.linalg.norm(P - init_C, axis=2), 0.01),
        0,
        1,
    )
    P = init_C + (P - init_C) * (strength[:, None] * clip)[..., None]
    R = project_rotation(init_R + strength[:, None, None, None] * (R - init_R))
    t = P - (R @ x["mid"][:, None, :, None])[..., 0]
    quality = dict(
        before=q,
        after=u,
        gain=float(alpha),
        pairs=int((active.sum(1) > 0).sum()),
        match=int(active.sum()),
    )
    return dict(x, R=R, t=t, C=P), quality
