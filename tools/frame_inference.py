"""Single-frame optional RGB-D paths for the standalone model.

All data are supplied by the caller. A cache is local to the input observation
and model, keyed by requested CAD and the original uncompressed mask.
"""

from __future__ import annotations
from dataclasses import replace
import io
import numpy as np
import torch
from . import pose_recovery as recovery, pose_consensus as votes
from . import residual_search as rescue, quarter_rotation as quarter, rotation_fusion as merge
from . import isolated_proposals as extra, prompt_budget as focus
from . import pose_modes as modes, sidewall_alignment as phase
from . import instance_ownership as ownership, scene_verification as scene
from . import unclaimed_surfaces as orphans, axis_flips as flip
from .validation import require

STACKS = (
    "off",
    "raw",
    "recover",
    "cluster",
    "focus",
    "focus_peaks",
    "peaks",
    "adaptive",
)
FLIPS = ("off", "align", "retain")


def sources(names):
    available = set(names)
    require(
        set(rescue.FIVE) <= available <= set(rescue.SEVEN),
        "Expected five base streams and optional noctis or clon",
    )
    return tuple(name for name in rescue.SEVEN if name in available)


def _fingerprint(row):
    return row["oid"], tuple(row["seg"]["size"]), tuple(row["seg"]["counts"])


def remember(frame, db, net, rows, packet):
    """Save uncompacted original-direction modes for this frame's base prompts only."""
    if len(rows) == frame.base_count and all(
        r is frame.rows[i] for i, r in enumerate(rows)
    ):
        db.primary_packet = (net, tuple(map(_fingerprint, rows)), packet)


def _resolve(stack, owner, additional, turn, frame, poses):
    require(stack in STACKS and turn in FLIPS, "Unknown stack or flip type")
    soften = False
    if stack == "adaptive":
        from . import compute_budget, scoring_policy

        config = scoring_policy.options(
            compute_budget.choose(
                poses,
                frame.rows,
                frame.source_rows,
                {**(frame.catalog or {}), **frame.info},
                frame.meshes,
            )
        )
        stack = config["stack"]
        require(stack in STACKS and stack != "adaptive", "Invalid routing decision")
        soften = config.get("soften", False) and not owner
        owner = owner or config.get("ownership", False)
        additional = additional or config.get("orphans", False)
        if turn == "off":
            turn = config.get("flip", "off")
    require(
        turn in FLIPS and type(owner) is bool and type(additional) is bool,
        "Invalid stack settings",
    )
    return dict(
        stack=stack, ownership=owner, orphans=additional, flip=turn, soften=soften
    )


class _FrameRun:
    def __init__(self, app, frame, net, db, dev, settings):
        self.app, self.frame, self.net, self.db, self.dev = app, frame, net, db, dev
        self.key = frame.scene, frame.image
        self.base = frame.rows[: frame.base_count]
        self.config = settings
        available = sources(frame.detector_seconds)
        self.names = (
            available
            if settings["stack"] in ("focus", "focus_peaks") or len(available) == 7
            else rescue.FIVE
        )
        self.raw = [r for r in frame.source_rows if r["src"] in self.names]
        self.models = sorted(
            map(int, frame.catalog if frame.catalog is not None else frame.info)
        )
        self.stats = dict(
            **settings,
            sources=list(self.names),
            requests=0,
            reused=0,
            forward=0,
            stages={},
        )
        self.lookup = {}
        cached = getattr(db, "primary_packet", None)
        if (
            cached is not None
            and cached[0] is net
            and cached[1] == tuple(map(_fingerprint, self.base))
        ):
            self._store(self.base, cached[2])

    def _store(self, rows, packet):
        require(
            np.array_equal(packet["idx"], [r["id"] for r in rows]),
            "Shifted original-direction cache",
        )
        for j, row in enumerate(rows):
            self.lookup[_fingerprint(row)] = {
                k: v[j] for k, v in packet.items() if k != "idx"
            }

    def _requests(self, rows):
        recovery._ensure_meshes(self.app, self.frame, rows)
        return self.app.requests(
            replace(self.frame, rows=rows), self.dev, cache=self.db.input_cads
        )

    def _predict(self, xs):
        results = []
        for x in xs:
            y = self.net(x)
            results.append({k: y[k] for k in self.app.forward.FIELDS.values()})
        self.stats["forward"] += len(results)
        with np.load(
            io.BytesIO(self.app.forward.packet(results, 0)), allow_pickle=False
        ) as f:
            return dict(f)

    def _original(self, rows, xs=None):
        missing = {}
        for i, g in enumerate(rows):
            k = _fingerprint(g)
            if k not in self.lookup:
                missing.setdefault(k, i)
        self.stats["requests"] += len(rows)
        self.stats["reused"] += len(rows) - len(missing)
        if missing:
            subset = [dict(rows[i], id=j) for j, i in enumerate(missing.values())]
            prompts = (
                self._requests(subset)
                if xs is None
                else (xs[j] for j in missing.values())
            )
            self._store(subset, self._predict(prompts))
        samples = [self.lookup[_fingerprint(r)] for r in rows]
        return dict(
            {k: np.stack([v[k] for v in samples]) for k in samples[0]},
            idx=np.array([r["id"] for r in rows]),
        )

    def _rolls(self, rows):
        xs = list(self._requests(rows))
        first = self._original(rows, xs)
        second = self._predict(self.app.orbit.half_turn(x) for x in xs)
        main, _ = self.app.orbit.combine(first, second, rows, self.db, self.dev)
        third = quarter.packet(self.net, xs)
        self.stats["forward"] += len(rows)
        return main, third

    def _verify(self, rows, both, sources, ids=None):
        def solve(data):
            if ids is not None:
                data = {k: v[ids] for k, v in data.items()}
                data["idx"] = np.arange(len(rows))
            return rescue.solve(self.db, self.dev, self.key, rows, data, sources)

        return merge.fuse(solve(both[0]), solve(both[1]), self.db)[0]

    def _merge(self, tag, poses, more, count):
        updated, stats = merge.fuse(poses, more, self.db)
        self.stats["stages"][tag] = dict(stats, requests=count)
        return updated

    def _recovery(self, poses, offers):
        if not offers:
            return poses
        unique, indices = recovery._requests(offers)
        both = self._rolls(unique)
        for role in recovery.STAGES:
            selected = [j for j, r in enumerate(offers) if r["role"] == role]
            if not selected:
                continue
            rows = rescue.prepared([offers[j] for j in selected])
            more = self._verify(rows, both, self.names, [indices[j] for j in selected])
            poses = self._merge(role, poses, more, len(rows))
        return poses

    def _raw(self, poses, rows, peaks=False):
        if not rows:
            return poses
        pred = self._original(rows)
        if peaks:
            poses, stats = modes.apply(self.db, self.key, rows, pred, self.dev, poses)
            self.stats["stages"]["peaks"] = stats
            return poses
        plain = votes.evidence(rows, self.names, *votes.choose(pred))
        return self._merge("consensus", poses, plain, len(rows))

    def run(self, base):
        stack = self.config["stack"]
        poses = base
        prior = self.frame.rows
        used = list(prior)
        self._dense_used = used
        if stack in ("raw", "recover", "cluster"):
            if stack != "raw":
                offers = rescue.offers(self.raw, prior, base, self.models, self.names)
                used.extend(offers)
                poses = self._recovery(poses, offers)
            selected = votes.select(self.raw, self.names)
            used.extend(selected)
            poses = self._raw(poses, selected)
        if stack in ("focus", "focus_peaks"):
            selected = focus.choose(self.raw, prior, self.names)
            used.extend(selected)
            poses = self._raw(poses, selected, stack == "focus_peaks")
        if stack == "peaks":
            poses = self._raw(poses, self.base, True)
        sensor = self.db.frame(*self.key)
        stages = self.stats["stages"]
        if stack == "cluster":
            # Match the frame plan exactly: decisions depend on the unmodified
            # roll3 poses, not the protected detections above.
            new = extra.plan(self.raw, prior, base, self.models, self.names)
            used.extend(new)
            rows = rescue.prepared(new)
            if rows:
                add = self._verify(rows, self._rolls(rows), rescue.SEVEN)
                poses = self._merge("sweep", poses, add, len(rows))
            poses, stages["phase"] = phase.apply(sensor, self.db, poses)
            poses, stages["scene"] = scene.apply(sensor, self.db, poses)
        if self.config["orphans"]:
            additional = orphans.propose(sensor, self.db, poses, self.raw, used)
            rows = [
                dict(g, id=j, cluster=j, unified_prior=0.22 + 0.47 * g["score"])
                for j, g in enumerate(additional)
            ]
            self.stats["orphan_requests"] = len(rows)
            if rows:
                rivals = self._verify(
                    rows, self._rolls(rows), self.names + ("residual",)
                )
                add, stages["residual_phase"] = phase.apply(sensor, self.db, rivals)
                poses = self._merge("residual", poses, add, len(rows))
        if self.config["flip"] != "off" and poses:
            aligned, retained, stages["flip"] = flip.apply(sensor, self.db, poses)
            poses = aligned if self.config["flip"] == "align" else retained
        if self.config["ownership"]:
            original = poses
            poses, stages["ownership"] = ownership.apply(sensor, self.db, poses)
            if self.config.get("soften"):
                from .depth_agreement import soften

                poses = soften(original, poses)
        return poses, self.stats


def _finish_recovery(app, net, frame, db, dev, poses, roll3, protect, direct, consensus):
    fn = recovery.finish
    if len(frame.detector_seconds) == 6 and (protect != "off" or consensus):
        # Use the five-source rule when one supplemental detector
        # is unavailable, without changing the observation bound to the bank.
        def plan(original, base, mode):
            raw = [g for g in original.source_rows if g["src"] in rescue.FIVE]
            return recovery.plan(replace(original, source_rows=raw), base, mode)

        fn = app._local(fn.__wrapped__, plan=plan, sources=lambda _: rescue.FIVE)
    return fn(app, net, frame, db, dev, poses, roll3, protect, direct, consensus)


@torch.inference_mode()
def finish(
    app,
    net,
    frame,
    db,
    dev,
    poses,
    roll3,
    protect,
    direct,
    consensus,
    *,
    stack,
    ownership,
    orphans,
    flip,
):
    """Run recovery directly when the adaptive stack is disabled."""
    if frame.mode == "known_mask":
        return _finish_recovery(
            app, net, frame, db, dev, poses, roll3, protect, direct, consensus
        )
    if stack == "off" and not ownership and not orphans and flip == "off":
        return _finish_recovery(
            app, net, frame, db, dev, poses, roll3, protect, direct, consensus
        )
    require(
        protect in recovery.PROTECT and direct in recovery.DIRECT,
        "Invalid recovery arguments",
    )
    available = sources(frame.detector_seconds)
    require(
        frame.source_rows and frame.mode == "five_sources",
        "Stack needs full detector inputs",
    )
    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        cfg = _resolve(stack, ownership, orphans, flip, frame, poses)
        if cfg["stack"] == "off" and (protect != "off" or consensus):
            poses, roll3 = _finish_recovery(
                app, net, frame, db, dev, poses, roll3, protect, "off", consensus
            )
        runner = _FrameRun(app, frame, net, db, dev, cfg)
        output, stats = runner.run(poses)
        if stack == "adaptive":
            from .region_recovery import finalize
            mode={'cluster': 'both', 'focus_peaks': 'both'}.get(cfg["stack"], "base")
            output, stats["second_look"] = finalize(runner, output, mode)
            from .disk_verification import enhance
            output, stats["dense"] = enhance(runner, output)
            from .fragment_recovery import recover
            output, stats["fragments"] = recover(runner, output)
        if "finish" in roll3:
            stats["recovery"] = roll3["finish"]
        stats["requested_stack"] = stack
        stats["available_sources"] = list(available)
        stats["direct"] = direct
        if direct != "off" and output:
            from . import direct_alignment

            output, stats["accepted"] = direct_alignment.align(
                db.frame(frame.scene, frame.image),
                db,
                output,
                appearance=direct == "appearance",
            )
    for p in output:
        require(
            (p["scene_id"], p["im_id"]) == (frame.scene, frame.image)
            and p["obj_id"] in frame.meshes
            and len(p["R"]) == 9
            and len(p["t"]) == 3
            and p["t"][2] > 0
            and 0 <= p["score"] <= 1
            and np.isfinite([*p["R"], *p["t"]]).all(),
            "Invalid frame result",
        )
    stats["total"] = len(output)
    return output, dict(roll3, finish=stats)
