"""Reuse identical RGB-D prompts within one call of the adaptive ensemble.

No cached value depends on another frame. The model, CADs, and image arrays
remain immutable for the duration of the call. The original fusion, search,
verification and ranking code receives all rows, including duplicate prompts.
"""

from __future__ import annotations

from collections import OrderedDict
from inspect import unwrap
from types import SimpleNamespace

import numpy as np
import torch

from tools import inference_pipeline as app
from tools.validation import require
from tools.surface_roles import _local


class _Prompt(dict):
    """Keep the cache identity outside the network's tensor dictionary."""

    __slots__ = ("key",)

    def __init__(self, data, key):
        super().__init__(data)
        self.key = key


def _rotated(x, fn):
    # A transformed context crop has no standard-prompt identity to inherit.
    data = fn(x)
    return _Prompt(data, (x.key, fn)) if isinstance(x, _Prompt) else data


def _half(x):
    return _rotated(x, app.orbit.half_turn)


def _quarter(x):
    return _rotated(x, app.quarter_rotation.quarter_turn)


def _remember(cache, key, value, limit):
    cache[key] = value
    if len(cache) > limit:
        cache.popitem(last=False)
    return value


class _Frame:
    """One camera, one immutable model, a bounded crop and response cache."""

    def __init__(self, net, frame, capacity=96):
        require(capacity > 0 and not net.training, "Expected a frozen model")
        self.net, self.frame, self.capacity = net, frame, capacity
        self.crops, self.responses = OrderedDict(), OrderedDict()
        self.crop_hits = self.forward_hits = self.calls = 0
        mm = frame.depth * frame.depth_scale
        mm[frame.depth == 65535] = 0
        self.depth = mm * 0.001

    @property
    def training(self):
        return self.net.training

    def requests(self, frame, dev, *, cache=None):
        # The adaptive path also creates one-mask subframes. Require the same
        # camera and the same CAD objects before sharing work with those calls.
        src = self.frame
        require(
            frame.rgb is src.rgb and frame.depth is src.depth and frame.K is src.K
            and frame.depth_scale == src.depth_scale,
            "Unexpected camera change inside one frame",
        )
        bank = {} if cache is None else cache
        for row in frame.rows:
            oid = row["oid"]
            mesh, meta = frame.meshes[oid], frame.info[str(oid)]
            require(
                mesh is src.meshes[oid] and meta is src.info[str(oid)],
                "Unexpected model change inside one frame",
            )
            if oid not in bank:
                bank[oid] = app.adapter.cad_entry(mesh, meta, dev)
            seg = row["seg"]
            mask = tuple(seg["size"]), tuple(seg["counts"])
            if mask in self.crops:
                crop = self.crops[mask]
                self.crops.move_to_end(mask)
                self.crop_hits += 1
            else:
                # The crop contains no CAD tensors. Different labels assigned
                # to one mask can share pixels, but never share a response.
                crop = app.adapter.request(
                    src.rgb, app._mask(seg), self.depth, src.K, {}, dev, True,
                    crop_size=src.crop_size,
                )
                _remember(self.crops, mask, crop, self.capacity)
            yield _Prompt({**crop, **bank[oid]}, (oid, mask))

    def __call__(self, x):
        key = x.key if isinstance(x, _Prompt) else None
        if key is not None and key in self.responses:
            self.forward_hits += 1
            self.responses.move_to_end(key)
            return self.responses[key]
        self.calls += 1
        y = self.net(dict(x))
        fields = {field: y[field] for field in app.forward.FIELDS.values()}
        if key is not None:
            _remember(self.responses, key, fields, 3 * self.capacity)
        return fields


def _validate(raw, n, start):
    """The same packet invariants as gpu_packet.packet, after transfer."""
    live = raw["mode_valid"]
    require(live.dtype == np.bool_ and live.shape == (n, 128), "Invalid survivor mask")
    any_live = live.any(axis=1)
    for name in ("selected_mode", "parent_selected"):
        choice = raw[name]
        require(choice.dtype == np.int64 and choice.shape == (n,), "Selected shape")
        require(
            np.all(choice < live.shape[1])
            and np.array_equal(live[np.arange(n), np.maximum(0, choice)], any_live),
            "Selected invalid mode",
        )
        choice[~any_live] = -1
    for value in raw.values():
        if value.dtype.kind == "f":
            require(np.isfinite(value[live]).all(), "Nonfinite valid slot")
    raw["idx"] = np.arange(start, start + n, dtype="i8")
    return raw


def _packet(rows, start):
    """Transfer the 14 fields once without a temporary NPZ or per-field sync."""
    host = {}
    device = rows[0]["valid"].device
    require(device.type == "cuda", "Expected CUDA predictions")
    for name, field in app.forward.FIELDS.items():
        v = torch.stack([r[field] for r in rows])
        require(v.device == device, "Mixed prediction devices")
        if v.is_floating_point():
            v = v.float()
        dst = torch.empty(v.shape, device="cpu", dtype=v.dtype, pin_memory=True)
        dst.copy_(v, non_blocking=True)
        host[name] = dst.numpy()
    torch.cuda.current_stream(device).synchronize()
    return _validate(host, len(rows), start)


def _infer_part(net, frame, dev, bank, rows, *, xs=None):
    dev = app._cuda(dev)
    require(not net.training, "Load the model in eval mode")
    db = app._bank(frame, dev, bank)
    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        if xs is None:
            xs = list(net.requests(app.replace(frame, rows=rows), dev, cache=db.input_cads))
        primary = _packet([net(x) for x in xs], rows[0]["id"])
        app.frame_inference.remember(frame, db, net, rows, primary)
        flipped = _packet([net(_half(x)) for x in xs], rows[0]["id"])
        return app.orbit.combine(primary, flipped, rows, db, dev)


# Tag only the known transforms. All unexpected requests bypass the pose cache.
# Private function bindings keep the original runtime untouched, including when
# two different engines are active in the same interpreter.
_third = _local(app.quarter_rotation.packet, quarter_turn=_quarter)
_solve = _local(unwrap(app.quarter_rotation.solve), packet=_third)


class _Runner(app.frame_inference._FrameRun):
    _rolls = _local(app.frame_inference._FrameRun._rolls, quarter=SimpleNamespace(packet=_third))

    def _predict(self, xs):
        rows = [self.net(x) for x in xs]
        self.stats["forward"] += len(rows)
        return _packet(rows, 0)


_finish = _local(unwrap(app.frame_inference.finish), _FrameRun=_Runner)


@torch.inference_mode()
def run_frame(net, frame, device, *, stats=None):
    """Return the adaptive seven-element result, with optional cache telemetry."""
    session = _Frame(net, frame)
    third = _local(
        unwrap(app._orthogonal), requests=session.requests,
        quarter_rotation=SimpleNamespace(solve=_solve),
    )
    # Dense one-mask checks already use the same camera and matching CAD.
    # Keep their own geometry bank and their original stack="off" semantics.
    nested = _local(unwrap(app.run_frame), _infer_part=_infer_part, _orthogonal=third)
    proxy = SimpleNamespace(**vars(app))
    proxy.requests = session.requests
    proxy.run_frame = nested
    proxy._infer_part = _infer_part
    proxy.orbit = SimpleNamespace(half_turn=_half, combine=app.orbit.combine)
    execute = _local(
        unwrap(app.run_frame), _infer_part=_infer_part, _orthogonal=third,
        frame_inference=SimpleNamespace(finish=_finish),
        sys=SimpleNamespace(modules={app.__name__: proxy}),
    )
    try:
        return execute(session, frame, device, stack="adaptive", with_roll3=True)
    finally:
        if stats is not None:
            stats.update(
                crop_reuse=session.crop_hits, reused_forward=session.forward_hits,
                forwards=session.calls,
            )
        session.crops.clear()
        session.responses.clear()
