"""Pose estimation from masks in calibrated camera groups.

The solver has no detector configuration. All decisions use image measurements,
geometry, the camera graph, and the confidence of each individual proposal.
"""

from dataclasses import replace
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import blake2b
import math
import time

import numpy as np
import torch

from auto6d import Detection, Observation, camera, rank as candidates
from auto6d.solver import Solver, request, adapter, transform_pose
from auto6d.engine import _singleton, _normalize, validate
from auto6d.inputs import depth_supported
from tools.validation import require
from tools.crop_size import validate_crop_size
from auto6d.association import Group
from .matching import associate
from .masks import spread
from .refinement import edge_project, measured, refine_rgb


def _partitions(observation):
    """Remove detector metadata. Explicit physical identities remain separate."""
    validate(observation)
    partitions = {}
    tagged = {}
    for i, v in enumerate(observation.views):
        for j, d in enumerate(v.detections):
            label = d.instance
            if label is not None:
                require(isinstance(label, str) and label, "Expected a nonempty instance string")
                require(
                    tagged.setdefault(label, d.oid) == d.oid,
                    "An instance cannot refer to different CADs",
                )
            rows = partitions.setdefault(label, [[] for _ in observation.views])[i]
            require(label is None or not rows, "An instance can appear only once per camera")
            # Keep indices only for returning evidence in the caller's coordinates.
            rows.append(
                (j, Detection(d.oid, np.ascontiguousarray(d.mask), float(d.score), instance=label))
            )

    def key(item):
        d = item[1]
        return -d.score, d.oid, blake2b(np.packbits(d.mask), digest_size=16).digest()

    for label, group in partitions.items():
        canonical = []
        original = []
        for v, row in zip(observation.views, group):
            row.sort(key=key)
            clean = _normalize(replace(v, detections=[d for _, d in row], frame_key=(0, 0), clock={}))
            canonical.append(replace(clean, K=np.asarray(clean.K).reshape(3, 3)))
            original.append([j for j, _ in row])
        yield label, Observation(canonical, observation.models), original


def _tagged_request(obs):
    """Only a validated geometric fit may connect two named masks."""
    keys = [(i, 0) for i, v in enumerate(obs.views) if v.detections]
    if len(keys) == 1:
        i, j = keys[0]
        selected = _singleton(obs.views[i], i, j)
    else:
        diam = {o: float(meta["diameter"]) for o, (_, meta) in obs.models.items()}
        tracks = associate(obs.views, diam)
        require(
            len(tracks) == 1 and tracks[0].indices == tuple(keys), "Unverified instance association"
        )
        selected = tracks[0]
    linked = int(len(keys) > 1)
    return [(selected, None)], dict(
        linked=linked,
        tracks=linked,
        ref=int(keys[0][0] == 0),
        spatial=1,
        kept=1,
        aux=int(keys[0][0] != 0),
        dense=False,
    )


def select_rgb(obs):
    ref = obs.views[0]
    diam = {o: float(m["diameter"]) for o, (_, m) in obs.models.items()}
    tracks = associate(obs.views, diam)
    linked = {}
    other = []
    for g in tracks:
        if g.indices[0][0] == 0:
            linked.setdefault(g.indices[0][1], g)
        else:
            other.append(g)

    def quality(j):
        d = ref.detections[j]
        g = linked.get(j)
        return d.score + (0.25 * g.prior + 0.035 * len(g.indices) if g else 0.0)

    order = sorted(range(len(ref.detections)), key=lambda j: -quality(j))
    unique, alt = spread(ref, order)
    dense = (
        len(unique) >= 26
        or max(Counter(ref.detections[k].oid for k in unique).values(), default=0) >= 10
    )
    # Retain separated sites and the strongest remaining alternative labels. All
    # linked sites have the same triangulation bonus regardless of proposal origin.
    kept = unique + alt[: max(14, 52 - len(unique))]
    chosen = []
    for j in kept:
        d = ref.detections[j]
        if j in linked:
            g = linked[j]
            chosen.append(
                (
                    replace(g, prior=min(0.995, 0.59 * d.score + 0.41 * g.prior)),
                    None,
                )
            )
        else:
            chosen.append((_singleton(ref, 0, j), None))
    # A second solve among peer cameras checks assignments without a reference.
    if len(obs.views) > 1 and ref.detections:
        peers = [replace(ref, detections=[]), *obs.views[1:]]
        other = associate(peers, diam) + other

    def linked_quality(g):
        return (
            g.prior
            + 0.025 * len(g.indices)
            + 0.08 * sum(min(1.0, obs.views[i].detections[j].score / 0.62) for i, j in g.indices)
        )

    order = sorted(other, key=linked_quality, reverse=True)
    selected = []
    for g in order:
        d = diam[g.oid]

        def duplicate(t):
            if t.oid != g.oid:
                return False
            if len(set(t.indices) & set(g.indices)) >= 2:
                return True
            if (
                t.center is not None
                and g.center is not None
                and np.linalg.norm(t.center - g.center) < 0.19 * d
            ):
                return True
            return False

        if any(duplicate(t) for t, _ in chosen):
            continue
        if any(duplicate(t) for t in selected):
            continue
        if len(selected) >= 8 and g.prior < 0.19:
            continue
        selected.append(g)
        if len(selected) >= (14 if dense else max(12, min(26, 42 - len(kept)))):
            break
    chosen.extend((g, None) for g in selected)
    if not chosen:
        for i, v in enumerate(obs.views):
            chosen.extend((_singleton(v, i, j), None) for j in range(min(4, len(v.detections))))
    return chosen, dict(
        linked=len(linked),
        ref=len(ref.detections),
        spatial=len(unique),
        kept=len(kept),
        aux=len(selected),
        dense=dense,
        tracks=len(tracks),
    )


def center(bank, p):
    offset, d = bank[p["oid"]]
    return np.reshape(p["R"], (3, 3)) @ offset + p["t"], d


def residual(obs, initial, bank, initial_jobs):
    # Keep detector locations whose silhouettes remain unexplained after pose verification.
    known = []
    used = set()
    votes = defaultdict(list)
    points = []
    for row in sorted(initial, key=lambda p: -p["score"]):
        if row["score"] < 0.026 or len(row["indices"]) < 2 or sorted(row["support"])[-2] < 0.48:
            continue
        o = row["obj_id"]
        point, d = center(bank, dict(row, oid=o))
        known.append((o, point, d, row["score"]))
        used.update(tuple(x) for x in row["indices"])
        votes[o].append(row["score"])
        points.append(point[2])
    if points:
        spread = max(0.22 * np.median(points), 2 * np.median([u[2] for u in known]))
        lo, hi = np.quantile(points, [0.12, 0.88]) + [-spread, spread]
    else:
        lo, hi = 0.0, float("inf")
    views = []
    back = {}
    for i, v in enumerate(obs.views):
        masks = []
        for j, d in enumerate(v.detections):
            if (i, j) in used:
                continue
            back[i, len(masks)] = (i, j)
            masks.append(d)
        views.append(replace(v, detections=masks))
    stale = {(g.oid, tuple(g.indices)) for g, _ in initial_jobs}
    options = []
    for g in associate(views, {o: entry[1] for o, entry in bank.items()}):
        links = tuple(back[tuple(x)] for x in g.indices)
        if (g.oid, links) in stale or g.center is None:
            continue
        q = 0.65 * g.prior + 0.18 * np.mean([obs.views[k].detections[j].score for k, j in links])
        q += 0.085 * min(3, len(links) - 1) + 0.095 * (links[0][0] == 0)
        q += 0.14 * min(1.0, sum(votes[g.oid]) / 0.18)
        q -= 0.17 * float(g.center[2] < lo or g.center[2] > hi)
        if any(
            np.linalg.norm(g.center - x) < 0.165 * (d + bank[g.oid][1]) and (o == g.oid or s > 0.06)
            for o, x, d, s in known
        ):
            continue
        if q > 0.305:
            options.append((q, replace(g, indices=links)))
    chosen = []
    for q, g in sorted(options, key=lambda t: -t[0]):
        if any(
            np.linalg.norm(g.center - r.center) < 0.14 * (bank[g.oid][1] + bank[r.oid][1])
            for r, _ in chosen
        ):
            continue
        chosen.append((g, None))
        if len(chosen) >= 10:
            break
    return chosen


def local(p, cameras):
    votes = sorted(p["support"], reverse=True)
    multi = len(votes) > 1
    pair = votes[1] if multi else 0.38
    sensor = bool(p["depth_views"])
    z = p.get("surface", 0.0) if p.get("live", 0) > 0.4 else 0.0
    edge = p.get("edge", 0.25)
    gap = min(1.0, p.get("gap", 0.0))
    merit = p["merit"] + 0.28 * edge + 0.39 * z - 0.18 * gap + 0.11 * pair + 0.06 * p.get("hit", 0.0)
    # Reduce the advantage of an unverified single camera, while leaving low-visibility sites in the table.
    q = p["score"] * (0.23 + 0.77 * p["prior"])
    if multi:
        q *= 0.32 + 0.68 * min(1.0, pair / 0.67)
    if cameras > 1 and not multi and not sensor:
        q *= 0.32
    if p.get("live", 0.0) > 0.4 and not sensor:
        q *= 0.75
    q *= math.exp(
        3.55 * (min(0.65, edge) - 0.65)
        + 2.95 * min(0.54, z)
        - 0.72 * gap
        + 0.78 * p.get("hit", 0.0)
        + 0.4 * p["quality"]
        + 0.6 * (p["fit"] - 0.52)
    )
    return merit, q


def rank(groups, bank, cameras):
    winner = []
    for group in groups:
        values = [local(p, cameras) for p in group]
        i = max(range(len(values)), key=lambda i: values[i][0])
        p = group[i]
        q = values[i][1]
        if q > 0:
            winner.append(dict(p, score=q))
    if not winner:
        return []
    cat = np.array([r["oid"] for r in winner])
    center = np.stack([bank[o][0] for o in cat])
    dia = np.array([bank[o][1] for o in cat])
    r = np.array([p["R"] for p in winner]).reshape(-1, 3, 3)
    x = np.array([p["t"] for p in winner]) + (r @ center[..., None])[..., 0]
    score = np.array([w["score"] for w in winner])
    # Coincident independent evidence and competition are within the same image only.
    dist = np.linalg.norm(x[:, None] - x, axis=2) / (0.5 * (dia[:, None] + dia))
    same = cat[:, None] == cat
    rel = score / (score + 0.013)
    # Independent evidence comes from distinct cameras or a fresh pose fit
    # with measured depth. Multiple 2D methods on one frame do not earn a vote.
    views = np.array([sum(1 << k for k, _ in p["indices"]) for p in winner])
    observed = np.array([p["depth_views"] > 0 for p in winner])
    ind = (views[:, None] != views) | (observed[:, None] != observed)
    support = (same * ind * np.exp(-((dist / 0.12) ** 2)) * rel).max(1)
    rival = (~same * np.exp(-((dist / 0.13) ** 2)) * score).max(1)
    margin = rival / (rival + score + 0.008)
    # Estimate class support only from other, well-separated positions.
    witness = (same & (dist > 0.33)) * (score / (score + 0.055))
    others = np.minimum(1.0, witness.sum(1) / 2.2)
    final = score * np.exp(0.68 * support - 0.92 * margin + 0.46 * others)
    accepted = []
    out = []
    for i in np.argsort(-final, kind="stable"):
        p = winner[i]
        if any(same[i, j] and dist[i, j] < (0.15 if not ind[i, j] else 0.205) for j in accepted):
            continue
        accepted.append(i)
        out.append(
            dict(
                obj_id=int(cat[i]),
                score=float(final[i]),
                R=p["R"],
                t=p["t"],
                indices=p["indices"],
                depth_views=p["depth_views"],
                support=p["support"],
            )
        )
    return out


def range_jobs(obs, pool, bank):
    choices = []
    positions = []
    for g in pool:
        p = max(g, key=lambda p: p["merit"])
        k = p["indices"]
        if p["depth_views"] or len(k) < 2:
            continue
        active = sum(depth_supported(obs.views[i], obs.views[i].detections[j]) for i, j in k)
        if not active:
            continue
        score = max(r["score"] for r in g) * p["prior"]
        ev = max(r.get("surface", 0) for r in g)
        if score < 0.012 or ev > 0.45:
            continue
        point, d = center(bank, p)
        if point[2] < 0:
            continue
        q = (
            (0.7 + min(0.3, score))
            * (1 - 0.5 * abs(ev))
            * (0.5 + min(0.5, score * 2))
            * (1 + 0.08 * active)
        )
        choices.append((q, point, d, p))
    result = []
    for q, x, d, p in sorted(choices, key=lambda t: -t[0]):
        if any(np.linalg.norm(x - c) < 0.20 * d for c in positions):
            continue
        positions.append(x)
        result.append(
            (
                Group(p["oid"], tuple(map(tuple, p["indices"])), p["prior"], x),
                "depth_joint",
            )
        )
        if len(result) >= 6:
            break
    return result


def depth_jobs(obs):
    v = obs.views[0]
    if v.depth is None:
        return []
    eligible = [i for i, d in enumerate(v.detections) if depth_supported(v, d)]
    grouped = spread(v, sorted(eligible, key=lambda i: -v.detections[i].score))
    primary, alternates = grouped
    order = (primary + alternates)[: max(30, len(primary) + 5, round(len(eligible) * 0.64))]
    return [(_singleton(v, 0, i), None) for i in order]


class GroupCache:
    """Share exact model requests across evaluations of a *single* physical camera group.

    Only the network shortlist is shared. Instance support, geometry, refinement
    and scoring are evaluated afresh for every input configuration. Lookup keys
    include the CAD and all measured inputs, including every mask, camera and
    depth array in order. The caller destroys this cache after each group.
    """

    def __init__(self, engine, models):
        self.engine = engine
        self.models = models
        self.slots = {}
        self.hits = 0
        self.reused_seconds = 0.0

    @staticmethod
    def hash(a):
        if a is None:
            return None
        a = np.ascontiguousarray(a)
        return (a.dtype.str, a.shape, blake2b(a, digest_size=32).digest())

    def view(self, v):
        return tuple(self.hash(a) for a in (v.rgb, v.depth, v.K, v.view_to_ref))

    def forward(self, net, x, descriptor, turned, back=None):
        key = (descriptor, turned)
        cached = self.slots.get(key)
        if cached is not None:
            packet, sec = cached
            self.hits += 1
            self.reused_seconds += sec
            return packet
        tic = time.perf_counter()
        packet = camera.shortlist(net(x), back)
        stable = {k: v.clone() for k, v in packet.items()}
        torch.cuda.synchronize(self.engine.device)
        self.slots[key] = (stable, time.perf_counter() - tic)
        return stable


def pack(net, x, memo, key):
    first = memo.forward(net, x, key, False)
    opposite = {k: v for k, v in first.items()}
    opposite["valid"] = torch.zeros_like(first["valid"])
    return first, {k: torch.stack([v, opposite[k]]) for k, v in first.items()}


def netpass(engine, obs, jobs, memo, crop_size):
    sensors_key = [memo.view(v) for v in obs.views]
    # Always retain both 64-slot proposal families. Spend a second orientation
    # only on physically supported but ambiguous sites.
    from ..rgbd_graph import request_network

    net = request_network(engine, crop_size, len(jobs))
    solver = Solver(net, obs, engine.device, crop_size=crop_size)
    result = []
    nrot = 0
    for g, _ in jobs:
        o = g.oid
        if o not in solver.cads:
            solver.cads[o] = adapter.cad_entry(*obs.models[o], engine.device)
        x, sensors = request(
            obs.views, g, solver.cads[o], engine.device, crop_size=crop_size, owner=solver
        )
        key = (
            crop_size,
            o,
            tuple((sensors_key[k], memo.hash(obs.views[k].detections[j].mask)) for k, j in g.indices),
        )
        first, raw = pack(net, x, memo, key)
        rows = candidates.shortlist(x, raw)
        if (
            (not rows or (rows[0]["fit"] < 0.56 or rows[0]["quality"] < 0.27))
            and g.prior > 0.44
            and nrot < max(2, len(jobs) // 10)
        ):
            alt, back = camera.transform(x, quarter=2, anchor=x["rgb"].shape[1] - 1)
            second = memo.forward(net, alt, key, True, back)
            nrot += 1
            raw = {k: torch.stack([v, second[k]]) for k, v in first.items()}
            rows = candidates.shortlist(x, raw)
        T = obs.views[g.indices[0][0]].view_to_ref
        c = obs.models[o][0].bounds.mean(0)
        d = obs.models[o][1]["diameter"]

        def transfer(p):
            row = transform_pose(dict(p, oid=o), T)
            if g.center is not None:
                row["gap"] = float(
                    np.linalg.norm(np.array(row["R"]).reshape(3, 3) @ c + row["t"] - g.center) / d
                )
            return row

        pool = [transfer(p) for p in rows]
        if g.center is not None and not any(
            r["gap"] < 0.50 and sorted(r["support"])[-2] > 0.33 for r in pool
        ):
            local = T[:3, :3].T @ (g.center - T[:3, 3])
            pool.extend(transfer(p) for p in candidates.recenter(x, raw, local))
        valid = [
            p
            for p in pool
            if p["t"][2] > 0 and p["score"] > 0 and p.get("gap", 0) < 1.5 and np.isfinite(p["score"])
        ]
        if not valid:
            continue
        for p in valid:
            p.update(
                indices=g.indices,
                prior=float(g.prior),
                depth_views=sum(sensors),
            )
        result.append(valid)
    return result, nrot


def _solve(engine, obs, memo, crop_size, polish, tagged):
    cameras = len(obs.views)
    rgb = replace(obs, views=[replace(v, depth=None) for v in obs.views])
    bank = {o: (m.bounds.mean(0), float(meta["diameter"])) for o, (m, meta) in obs.models.items()}
    has_depth = any(v.depth is not None and v.depth.any() for v in obs.views)
    dev = engine.device

    def scope():
        return engine.runtime.observation() if engine.runtime is not None else nullcontext()

    def solve(views, jobs):
        stats["joint"] += sum(len(g.indices) > 1 for g, _ in jobs)
        groups, _ = netpass(engine, views, jobs, memo, crop_size)
        if polish:
            stats["edge_updates"] += edge_project(views, groups, dev)
        return groups

    # A tagged partition contains exactly one object. Its masks cannot be
    # reassigned to another track or suppressed by a second named instance.
    selected, stats = _tagged_request(obs) if tagged else select_rgb(rgb)
    stats.update(joint=0, edge_updates=0, sensor=0, joint_retries=0)
    with scope():
        raw = solve(rgb, selected)
        need = [] if tagged else residual(rgb, rank(raw, bank, cameras), bank, selected)
        added = solve(rgb, need)
    groups = raw + added
    stats.update(extra=len(need), cameras=cameras)
    if has_depth:
        with scope():
            requests = depth_jobs(obs)
            # In a mixed rig the first camera may supply only an RGB image.
            # Use the linked views' own measurements in their native frames.
            if tagged or obs.views[0].depth is None or not obs.views[0].depth.any():
                occupied = {tuple(g.indices) for g, _ in requests}
                for g, _ in selected:
                    if tuple(g.indices) in occupied:
                        continue
                    if any(
                        depth_supported(obs.views[i], obs.views[i].detections[j]) for i, j in g.indices
                    ):
                        requests.append((g, None))
            direct = solve(obs, requests)
            groups = measured(obs, raw + direct, dev) + measured(obs, added, dev)
            retries = [(g, None) for g, _ in range_jobs(obs, groups, bank)]
            more = solve(obs, retries)
            groups += measured(obs, more, dev)
            stats.update(sensor=len(requests), joint_retries=len(retries))
    poses = rank(groups, bank, cameras)
    if polish and not has_depth:
        poses, changed = refine_rgb(obs.views, obs.models, poses)
        stats["edge_updates"] += changed
    return poses, stats


@torch.inference_mode()
def predict(engine, observation, cache=None, *, crop_size=384, polish=True):
    """Return rows and telemetry for a calibrated rig, in the reference camera.

    Each row contains a row-major rotation, millimetre translation and evidence
    indices pointing into the original views. A physical instance tag constrains
    matching and output cardinality without changing the underlying network.
    """
    crop_size = validate_crop_size(crop_size)
    memo = cache if cache is not None else GroupCache(engine, observation.models)
    require(
        memo.engine is engine and memo.models is observation.models,
        "Cache must belong to one model and camera group",
    )
    hits, sec = memo.hits, memo.reused_seconds
    stats = dict(
        linked=0,
        ref=0,
        spatial=0,
        kept=0,
        aux=0,
        dense=False,
        tracks=0,
        extra=0,
        cameras=len(observation.views),
        sensor=0,
        joint=0,
        joint_retries=0,
        edge_updates=0,
        transferred=0,
    )
    poses = []
    dev = engine.device
    with engine._lock, torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        for label, obs, original in _partitions(observation):
            rows, info = _solve(engine, obs, memo, crop_size, polish, label is not None)
            # One CAD with exactly one mask in every view is a single-object
            # request. Keep its best supported solution across RGB and depth.
            one = (
                all(len(v.detections) == 1 for v in obs.views)
                and len({v.detections[0].oid for v in obs.views}) == 1
            )
            if rows and (label is not None or one):
                rows = [max(rows, key=lambda x: x["score"])]
            for p in rows:
                p["indices"] = tuple((i, original[i][j]) for i, j in p["indices"])
                if label is not None:
                    p["instance"] = label
                poses.append(p)
            for k, v in info.items():
                if k == "dense":
                    stats[k] |= v
                elif k != "cameras":
                    stats[k] += v
        torch.cuda.synchronize(dev)
    if any("instance" in p for p in poses):
        poses.sort(key=lambda p: -p["score"])
    stats["transferred"] = sum(all(i != 0 for i, _ in p["indices"]) for p in poses)
    stats.update(shared=memo.hits - hits, shared_seconds=memo.reused_seconds - sec)
    return poses, stats
