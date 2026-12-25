"""64 native V11-F queries and 64 independent geometric groups.

Only the proposal generator and candidate-axis supervision differ from the
signed predecessor. Both branches pass through the shared three-step pose
solver, full joint verifier, and symmetry-aware suppression. Cameras always
share the same physical CAD role assignment. There is no teacher lane after
the predecessor checkpoint (the teacher expired at step 8000).
"""

import math
import torch
import torch.nn.functional as F
from pose6d.v11f_pose import (
    _run,
    _prior,
    _proper6,
    _unit,
    _exp,
    _select,
    _dlt,
    _metric,
    _rotation_valid,
    _step,
    _safe_pose,
    _set_cost,
    _masked,
    _orbit,
    _assignment_loss,
    geometric_errors,
    _origin,
    _context,
    _refine,
    _verify,
    _render,
)
from . import v11f_roles_model as roles, v11f_dual128_route as route

A = 64
B = route.N
HYP = A + B


def _dual_cost(error, active):
    # Preserve best-of-set gradients and give each live proposal mechanism
    # a direct learning signal, even when the other one wins consistently.
    cost = _set_cost(error, active)
    arms = [active[:A], active[A:]]
    split = sum(_set_cost(v, m) for v, m in zip(error.split(A), arms, strict=True))
    return 0.75 * cost + 0.25 * split / torch.stack(
        [m.any() for m in arms]
    ).sum().clamp_min(1)


def _seed(bank, g, f):
    init = bank["initialization"]
    token = f["token"]
    live = f["valid"].bool() & (g["w"][:, None, None] > 1e-4)
    surface = f["surface"][:512]
    keys = token + surface[None, :, None].to(token) * 0.25
    keys = keys.flatten(0, 2)[None]
    valid = live.flatten()[None]
    keys = torch.cat((keys, torch.zeros_like(keys[:, :1])), 1)
    padding = ~torch.cat((valid, ~valid.any(-1, keepdim=True)), 1)
    query = init["queries"].weight[None]
    for read, self_attn in zip(init["read"], init["interact"], strict=True):
        query = _run(read, query, keys, padding)
        query = _run(self_attn, query.reshape(4, 16, -1)).reshape(1, A, -1)
    query = query[0]
    head = init["seed"](query).float()
    descriptor = init["assignment"](query).float()
    with torch.autocast(token.device.type, enabled=False):
        base, has_depth = _prior(g, f)
        # Deterministic coverage of SO(3) at random initialization. No query index
        # enters the downstream verifier.
        n = torch.arange(A, device=base.device).remainder(16).float()
        angle = n * 2.39996323
        z = 1 - 2 * (n + 0.5) / 16
        s = (1 - z.square()).sqrt()
        axis = torch.stack((angle.cos() * s, angle.sin() * s, z), -1)
        spread = _exp(axis * (n * 1.324717957).sin()[:, None] * math.pi)
        prior = spread[:, :, :2].mT.flatten(1)
        R = _proper6(prior + 0.35 * head[:, :6])
        # Preserve the learned 16-slot frame. Each additional group explores
        # a different half turn around a principal CAD axis, about the centroid.
        # The dyadic products are independent of eigenvector signs.
        with torch.no_grad():
            xyz = g["canonical_X"] / g["d"]
            axes = torch.linalg.eigh(xyz.T @ xyz)[1].T
            eye = torch.eye(3, device=R.device)
            flips = 2 * axes[:, :, None] * axes[:, None, :] - eye
            rotations = torch.cat([eye[None], flips]).repeat_interleave(16, 0)
        R = R @ rotations
        scale = torch.where(has_depth, 0.1, 0.65)
        # Camera-plane centre, log distance and pose confidence must have
        # independent outputs. A negative quality label must never reduce Z.
        delta = F.pad(head[:, 6:8].tanh(), (0, 1))
        u = base * torch.exp(scale * head[:, 8:9].tanh()) + g["d"] * 0.5 * delta
        key = _unit(token.float().unflatten(-1, (3, 256)).mean(-2))
        affinity = (_unit(descriptor) @ key.flatten(0, 2).T).reshape(
            A, *live.shape
        ) * 10
        quality = f["logit"].float().clamp(-24, 24)
        dust = f["null_logit"].float().clamp(-24, 24)
        logits = (affinity + quality).masked_fill(~live[None], -1e4)
        null = dust[None, ..., None].expand(A, -1, -1, -1)
        probs = torch.cat([logits, null], -1).log_softmax(-1)
        return R, u, probs, head[:, 9]


def _initial(g, f, R, u, logp):
    X = g["X"][:512]
    with torch.no_grad():
        obs = _select(g, f, logp, R, u, 1e4)
        Rd, ud, good = _dlt(g, X, obs)
        mode = torch.arange(A, device=X.device) % 16
        metric_ids = mode >= 12
        Rm, um, metric = _metric(g, X, {k: v[metric_ids] for k, v in obs.items()})
        from pose6d.v11f_bearing import perspective, bearing_error

        # Compare fits in the camera plane before enforcing the common rigid
        # pose. Planar anchors continue to use the calibrated homography.
        Rp, up, stable = perspective(g, X, obs)
        usep = (
            stable
            & _rotation_valid(Rp)
            & (
                ~good
                | (bearing_error(g, X, Rp, up, obs) < bearing_error(g, X, Rd, ud, obs))
            )
        )
        Rd = torch.where(usep[:, None, None], Rp, Rd)
        ud = torch.where(usep[:, None], up, ud)
        prefer = (mode >= 4) & ((mode % 2 == 0) | (mode >= 12)) & (usep | good)

        def choose(r, t):
            a = bearing_error(g, X, r, t, obs)
            p = bearing_error(g, X, R, u, obs)
            return prefer & (a < p) & (t[:, 2] > 0.01)

        use = choose(Rd, ud)
        metric = metric & (um[:, 2] > 0.01)
        Rc = torch.where(use[:, None, None], Rd, R)
        uc = torch.where(use[:, None], ud, u)
        Rc[metric_ids] = torch.where(metric[:, None, None], Rm, Rc[metric_ids])
        uc[metric_ids] = torch.where(metric[:, None], um, uc[metric_ids])
        source = torch.where(mode < 4, 0, 1)
        source[metric_ids] = torch.where(metric, 2, 1)
        ray = source == 1
        for radius, delta in ((32.0, 0.3), (12.0, 0.15), (6.0, 0.08)):
            selected = _select(g, f, logp, Rc, uc, radius)
            rn, un, _ = _step(g, X, Rc, uc, selected, delta)
            Rc = torch.where(ray[:, None, None], rn, Rc)
            uc = torch.where(ray[:, None], un, uc)
    # Direct priors and metric registrations get fresh support as well. Only
    # evidence from measured Z (never the monocular proxy) is a depth residual.
    direct = source == 0
    Rc = torch.where(direct[:, None, None], R, Rc)
    uc = torch.where(direct[:, None], u, uc)
    obs = _select(g, f, logp, Rc, uc, 4.0)
    rn, un, _ = _step(g, X, Rc, uc, obs, 0.06)
    R = torch.where(direct[:, None, None], Rc, rn)
    u = torch.where(direct[:, None], uc, un)
    valid, count = _safe_pose(g, X, R, u, obs)
    return R, u, valid, source, count


def _loss(y, g, f, logp, seed, initial, states, trials, pre, out, teacher_factor):
    R0, u0, prior_logit = seed
    R, u, valid, source, count, observations = initial
    positive = y["positive"].bool().reshape(())
    usable = positive & g["mask"].any()
    K = y["image_K"].float().reshape(-1, 3, 3)[0]
    width = y["image_width"].float().reshape(-1)[0]
    Rs, us, S = _orbit(y, g["center"])
    d = g["d"]
    # Only A supplies learned seeds and peak assignment logits. Both
    # branches are supervised at initialization and every subsequent stage.
    # Exactly the group's 4096 fixed CAD samples, including withheld verification
    # points. Official evaluation uses the independently supplied BOP mesh.
    stack = [(R0, u0), (R, u)] + states + trials
    rots = torch.cat([a for a, b in stack])
    trans = torch.cat([b for a, b in stack])
    result = geometric_errors(g["X"], d, K, width, rots, trans, Rs, us)
    slices = [len(a) for a, b in stack]
    G = result["G"].split(slices)
    e3 = result["mssd_m"].split(slices)
    e2 = result["mspd_px"].split(slices)
    representatives = result["representative"].split(slices)[0]
    assignment = _assignment_loss(logp, f, g, y, S[representatives])
    active = valid & usable
    geo = (
        _dual_cost(G[4][:HYP], active)
        + 0.45 * _dual_cost(G[1], active)
        + 0.15 * _set_cost(G[0], torch.ones_like(active[:A]) & usable)
    )
    refine = G[0].new_zeros(())
    teach = refine
    for j in range(3):
        current = G[2 + j][:HYP]
        trial = G[5 + j][:HYP]
        last = G[1 + j][:HYP]
        # Retain a training path even when hard line search rejected both steps.
        improve = F.relu(trial - last.detach())
        refine = refine + _masked(current + 0.25 * trial + 0.5 * improve, active) / 3
        if len(G[2 + j]) > HYP:
            teach = teach + (G[2 + j][-1] + G[5 + j][-1]) / 6
    teach = teach * teacher_factor * usable

    def correct(i):
        return (e3[i][:HYP] < 0.1 * d) & (e2[i][:HYP] < 10) & usable

    match = correct(4)
    kept = out["valid"]
    live = out["raw_valid"]
    strict = match & live
    bins = torch.arange(1, 11, device=R.device).float()
    acceptance = torch.stack(
        (e3[4][:HYP] / (0.05 * d), e3[4][:HYP] / 0.002, e2[4][:HYP] / 5), 1
    )
    thresholds = (acceptance[..., None] < bins) & usable
    bce = F.binary_cross_entropy_with_logits
    quality = _masked(
        bce(out["bop_logits"], thresholds.float(), reduction="none").mean((1, 2))
        + bce(out["quality_logit"], strict.float(), reduction="none"),
        live,
    )
    request = torch.stack((usable, (match & kept).any())).float()
    coverage = bce(out["usable_logit"], request)
    # There is no "winner" for an all-wrong set.
    eligible = kept & match
    relative = out["quality_logit"].masked_fill(~kept, -1e4)
    rank = -_masked(relative.log_softmax(0), eligible)
    start_label = correct(0)
    prior = bce(prior_logit, start_label.float())
    # A differentiable saturated pair penalty promotes new basins without pushing
    # apart two already successful explanations of the same instance.
    c = out["centroid"]
    delta = (c[:, None] - c[None]) / d
    distance = delta.square().sum(-1) + 0.125 * (
        out["R"][:, None] - out["R"][None]
    ).square().sum((-1, -2))
    pairs = (live[:, None] & live[None] & ~(strict[:, None] & strict[None])).triu(1)
    diversity = _masked((-distance / 0.01).exp(), pairs) * usable
    total = (
        geo
        + 0.25 * refine
        + 0.35 * teach
        + 0.2 * assignment
        + 0.1 * prior
        + 0.5 * quality
        + 0.35 * rank
        + 0.4 * coverage
        + 0.03 * diversity
    )
    with torch.no_grad():
        i = out["selected"]
        pre_hit = correct(1) & valid
        chosen = kept[i]

        def number(t):
            return t.float().detach().reshape(())

        def metric(x):
            return number(torch.where(chosen & usable, x, 0.0))

        data = dict(
            proposed_oracle=pre_hit.any(),
            refined_oracle=(match & valid).any(),
            oracle=eligible.any(),
            top1=eligible[i],
            initial_top1=pre_hit[pre["selected"]] & pre["valid"].any(),
            refined_top1=strict[out["quality_logit"].masked_fill(~live, -1e4).argmax()],
            pose_valid=kept.any(),
            pose_geo=geo,
            pose_quality=quality,
            pose_rank=rank,
            pose_refine=refine,
            usable=usable,
            coverage=coverage,
            teacher=teach,
            pose_support=count[i],
            pose_assignment=assignment,
            pose_prior=prior,
            pose_diversity=diversity,
            pose_candidates=kept.sum(),
            mssd_rel=metric(e3[4][i] / d),
            mssd_mm=metric(e3[4][i] * 1000),
            mspd640=metric(e2[4][i]),
            pose_metric_valid=chosen & usable,
            initial_3d=(((source == 2) | (source == 3)) & valid).sum(),
            dual_a_slots=valid.new_tensor(A, dtype=torch.float32),
            dual_b_slots=valid.new_tensor(B, dtype=torch.float32),
            dual_a_valid=kept[:A].sum(),
            dual_b_valid=kept[A:].sum(),
            dual_a_hit=eligible[:A].any(),
            dual_b_hit=eligible[A:].any(),
            dual_a_only=eligible[:A].any() & ~eligible[A:].any(),
            dual_b_only=eligible[A:].any() & ~eligible[:A].any(),
            dual_b_top=chosen & (i >= A),
            dual_b_metric=((source == 3) & valid).sum(),
            dual_a_init=pre_hit[:A].any(),
            dual_b_init=pre_hit[A:].any(),
            dual_a_proper=valid[:A].sum(),
            dual_b_proper=valid[A:].sum(),
        )
    return total, {k: number(v) for k, v in data.items()}


def _refine_batch(m, g, f, R, u, zbuf, phase):
    # Query refinement is independent until the joint verification pass.
    rows = max(16, min(HYP, 256 // len(g["Q"])))
    parts = [
        _run(
            _refine,
            m,
            g,
            f,
            R[i : i + rows],
            u[i : i + rows],
            zbuf[i : i + rows],
            phase,
        )
        for i in range(0, len(R), rows)
    ]
    return (
        torch.cat([r[0] for r in parts]),
        torch.cat([r[1] for r in parts]),
        {k: torch.cat([r[2][k] for r in parts]) for k in parts[0][2]},
    )


_verify_all = roles._local(_verify, _dedup=roles._dedup)


def pose(bank, x, features, y=None, *, step=0):
    dev = x["points"].device
    with torch.autocast(dev.type, enabled=False):
        g = roles._rig(x, features)
    R0, u0, logp, prior = _seed(bank, g, features)
    with torch.autocast(dev.type, enabled=False):
        left = _initial(g, features, R0, u0, logp)
        right = route.proposals(g, features)
        R, u, valid, source, count = [
            torch.cat((a, b), 0) for a, b in zip(left, right, strict=True)
        ]
        assert R.shape == (HYP, 3, 3) and u.shape == (HYP, 3)
        initial = R, u, valid, source, count, None
    _context(bank, x, g, features)
    zbuf = _render(x, g, R, u)
    if y is not None:
        with torch.no_grad():
            pre = _verify_all(
                bank["verification"],
                g,
                features,
                R,
                u,
                zbuf,
                valid,
                u.new_zeros((HYP, 3)),
            )
    states, trials, history = [], [], []
    for phase in range(3):
        if phase:
            zbuf = _render(x, g, R, u)
        R, u, info = _refine_batch(bank["refinement"], g, features, R, u, zbuf, phase)
        states.append((R, u))
        trials.append((info["trial_R"], info["trial_u"]))
        history.append({k: v for k, v in info.items() if not k.startswith("trial")})
    stability = torch.stack([h["alpha"] for h in history], 1)
    final_z = _render(x, g, R, u)
    out = _run(
        _verify_all, bank["verification"], g, features, R, u, final_z, valid, stability
    )
    with torch.autocast(dev.type, enabled=False):
        out.update(
            initial_R=initial[0],
            initial_t=_origin(g, initial[0], initial[1]),
            initial_valid=valid,
            source=source,
            branch=(torch.arange(HYP, device=dev) >= A).long(),
            initial_support=count,
            update_history=history,
            loss=R.new_zeros(()),
            stats={},
        )
        if y is not None:
            out["loss"], out["stats"] = _loss(
                y,
                dict(g, X=g["canonical_X"]),
                features,
                logp,
                (R0, u0, prior),
                initial,
                states,
                trials,
                pre,
                out,
                0.0,
            )
    return out
