"""Apply the adaptive RGB-D estimator to a variable number of independent mask groups.

Slot labels are internal roles in a fixed proposal order. Only nonempty groups
enter the selector, support fractions, geometric fusion and recovery. All
bindings are local to the active group tuple. No SDK module state changes.
"""

from functools import lru_cache
from inspect import unwrap
from types import SimpleNamespace

import torch

from auto6d import ensemble
from tools import compute_budget, inference_pipeline as app, scoring_policy
from tools.surface_roles import _local
from tools.validation import require

ROLES = app.frame_inference.rescue.SEVEN


def _namespace(module, **changes):
    return SimpleNamespace(**{**vars(module), **changes})


def _groups(names):
    present = set(names)
    ordered = tuple(name for name in ROLES if name in present)
    require(ordered and len(ordered) == len(present), "Expected nonempty RGB-D proposal groups")
    return ordered


def _selector(names):
    # The first three slots seed the clusters, the first five expand them.
    # Preserve the two distinct budgets even if only one slot has observations.
    seed = names[:3]
    base = names[:5]
    p, s, c = app.primary, app.selection, app.coverage
    proposals = _local(p._proposals, NAMES=seed)
    primary = _namespace(p, NAMES=seed, frame=_local(p.frame, NAMES=seed, _proposals=proposals))
    choose = _local(s.choose, NAMES=base, base=primary)
    selection = _namespace(s, NAMES=base, frame=_local(s.frame, NAMES=base, base=primary, choose=choose))
    masks = _local(c._masks, five=selection)
    coverage = _namespace(c, extend=_local(c.extend, five=selection, _masks=masks))
    return _local(
        app._five,
        primary=primary,
        selection=selection,
        coverage=coverage,
        frame_inference=SimpleNamespace(sources=_groups),
    )


def _postprocessor(groups):
    # Bind both the votes' mean denominator and the row validator. The main
    # pass and the quarter-turn pass must call the same geometric solver.
    post = app.post
    fuse = _local(post.base.fuse, SOURCES=groups)
    finish = _local(post.base.finalize, fuse=fuse)
    solve = _local(post.solve_frame, finish=finish)
    refine = _local(unwrap(post.refine), SOURCES=groups, solve_frame=solve)
    return _namespace(post, SOURCES=groups, solve_frame=solve, refine=torch.inference_mode()(refine))


def _adaptive_finish(names):
    core = names[:5]
    rescue = _namespace(app.frame_inference.rescue, FIVE=core, SEVEN=names)
    # Keep the original paired supplemental-proposal budget. An incomplete
    # pair still contributes to the context and focus stages.
    budget = _namespace(rescue, SEVEN=names if len(names) == len(ROLES) else core)
    choose = _local(compute_budget.choose, rescue=budget)

    def resolve(stack, owner, additional, turn, frame, poses):
        require(stack == "adaptive", "Unexpected recovery request")
        info = {**(frame.catalog or {}), **frame.info}
        config = scoring_policy.options(choose(poses, frame.rows, frame.source_rows, info, frame.meshes))
        return dict(
            stack=config["stack"],
            ownership=owner or config.get("ownership", False),
            orphans=additional or config.get("orphans", False),
            flip=config.get("flip", "off") if turn == "off" else turn,
            soften=config.get("soften", False) and not owner,
        )

    class Runner(ensemble._Runner):
        __init__ = _local(app.frame_inference._FrameRun.__init__, sources=_groups, rescue=rescue)
        run = _local(app.frame_inference._FrameRun.run, rescue=rescue)

    return _local(ensemble._finish, sources=_groups, _FrameRun=Runner, _resolve=resolve)


@lru_cache(maxsize=32)
def _bindings(names):
    post = _postprocessor(names[:5])
    refine = _local(unwrap(app._refine_part), post=post)
    pipeline = _local(unwrap(app.run_frame), _refine_part=refine)
    private = _namespace(app, post=post, run_frame=pipeline)
    run_frame = _local(
        unwrap(ensemble.run_frame),
        app=private,
        _solve=_local(ensemble._solve, post=post),
        _finish=_adaptive_finish(names),
    )
    return _selector(names), run_frame


def prepare(view, models):
    """Build a calibrated single-frame input with the original, ordered mask evidence."""
    require(view.depth is not None, "RGB-D pose estimation needs registered depth")
    names = _groups(d.source for d in view.detections)
    grouped = {name: [] for name in names}
    for d in view.detections:
        grouped[d.source].append(d)
    scene, image = view.frame_key
    labels = {}
    packets = {}
    for name, detections in grouped.items():
        packets[name] = [
            dict(
                scene_id=scene,
                image_id=image,
                category_id=labels.setdefault(d.oid, len(labels) + 1),
                segmentation=app._rle(d.mask),
                score=float(d.score),
                time=0.0,
            )
            for d in detections
        ]
    raw = []
    select, _ = _bindings(names)
    rows, prompts, clocks, cut = select(packets, scene, image, view.depth.shape, raw)
    require(len(raw) == len(view.detections), "A proposal was lost during encoding")
    require(_groups(clocks) == names, "Changed active groups")
    bank = {compact: models[original] for original, compact in labels.items()}
    selected = {r["oid"] for r in rows}
    frame = app.Frame(
        scene,
        image,
        view.rgb,
        view.depth,
        1.0,
        view.K,
        {o: bank[o][0] for o in selected},
        {str(o): bank[o][1] for o in selected},
        rows,
        prompts,
        "five_sources",
        clocks,
        cut,
        raw,
        catalog={str(o): meta for o, (_, meta) in bank.items()},
        prepared_cads=bank,
    )
    return frame, {compact: original for original, compact in labels.items()}


@torch.inference_mode()
def run(net, frame, device, *, stats=None):
    """Run all rotations, adaptive verification and fusion in one frame-local cache."""
    names = _groups(row["src"] for row in frame.source_rows)
    require(names == _groups(frame.detector_seconds), "Invalid proposal group accounting")
    _, estimate = _bindings(names)
    return estimate(net, frame, device, stats=stats)
