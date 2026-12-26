"""CUDA graph replay and exact compaction of repeated per-hypothesis queries.

No pose, camera, input key, or refinement pass is dropped. Immutable CAD cache
entries stay owned by the host runtime. The private runner exists only while
tracing. Its attention path keeps dense keys, masked softmax and their reduction
order, and applies pointwise operators once for each indistinguishable row.
"""

from __future__ import annotations
from collections import Counter
from types import MethodType, SimpleNamespace
from copy import copy
from functools import partial
import torch
import triton
import triton.language as tl
from torch.utils._pytree import tree_flatten
from .graph_runtime import _equal, _Entry, _MESH, _signature, Runtime
from .tape import Tape, static, Rejected
from tools import pose_proposals, pose_ranker
from tools.surface_roles import _local, match_roles
from pose6d.pose_solver import _origin, _mat
from pose6d.rendering import render_poses, templates
from pose6d import matching as match
from torch.nn import functional as F


@triton.jit
def _keep(near, order, ok, result, N: tl.constexpr):
    j = tl.arange(0, N)
    valid = tl.load(ok + j).to(tl.int32)
    for row in range(N):
        i = tl.load(order + row).to(tl.int32)
        live = tl.max(tl.where(i == j, valid, 0), 0)
        conflict = tl.load(near + i * N + j)
        valid = tl.where((live != 0) & (i != j) & (conflict != 0), 0, valid)
    tl.store(result + j, valid != 0)


def _dedup(mesh, X, center, d, R, u, valid, scores):
    """Perform exactly the model's ordered suppression without scalar indexing."""
    cov = X.T @ X / len(X)
    sym = mesh["symmetries"].reshape(-1, 4, 4).float()
    if "sym_valid" in mesh:
        sym = sym[mesh["sym_valid"].reshape(-1).bool()]
    Rs = R[:, None] @ sym[None, :, :3, :3]
    us = (u - R @ center)[:, None] + _mat(R[:, None], sym[None, :, :3, 3]) + Rs @ center
    delta = R[:, None, None] - Rs[None]
    distance = (u[:, None, None] - us[None]).square().sum(-1) + (
        delta @ cov * delta
    ).sum((-1, -2))
    near = distance.amin(-1) < (0.02 * d).square()
    order = scores.masked_fill(~valid, -1.0).argsort(
        dim=0, descending=True, stable=True
    )
    result = torch.empty_like(valid, memory_format=torch.contiguous_format)
    _keep[(1,)](
        near.contiguous(),
        order.contiguous(),
        valid.contiguous(),
        result,
        len(R),
        num_warps=4,
    )
    return result


def _runner(net, tape, mesh, slot):
    def invoke(fn, *args):
        with torch.overrides._pop_mode_temporarily():
            return tape.action(fn, mesh, *args)

    def dynamic_render(req, R, t, side):
        return invoke(render_poses, R, t, side)

    def surface_render(x, g, R, u):
        return dynamic_render(x, R, _origin(g, R, u), 96)

    def duplicate(g, R, u, valid, scores):
        return invoke(
            _dedup, g["canonical_X"], g["center"], g["d"], R, u, valid, scores
        )

    def relation(x, R, u, d):
        return invoke(pose_ranker.relation, R, u, d)

    # Keep the same proposal path as eager execution, binding only the
    # variable-size mesh operations to the recording tape.
    verify = partial(pose_proposals._verify_all, dedup=duplicate)
    pose = _local(pose_proposals.pose, _render=surface_render, _verify_all=verify)

    def trunk(m, z):
        roles = torch.arange(4096, device=z["points"].device)
        data = dict(z, point_rgb=(None,), rgb_valid=(None,), templates=None)
        f = match_roles(m.bank, data, roles, slot=slot)
        return pose(m.bank, z, f)

    runner = copy(net)
    del runner.forward
    runner._modules = net._modules.copy()
    runner.backbone = MethodType(trunk, runner)
    runner.polisher = copy(net.polisher)
    runner.polisher._modules = net.polisher._modules.copy()
    runner.polisher.solve = MethodType(
        _local(net.polisher.solve.__func__, render_poses=dynamic_render),
        runner.polisher,
    )
    runner.ranker = copy(net.ranker)
    runner.ranker.forward = MethodType(
        _local(net.ranker.forward.__func__, relation=relation), runner.ranker
    )
    runner.polisher.rank_context = copy(net.polisher.rank_context)
    prev = SimpleNamespace(**vars(pose_ranker))
    prev.relation = relation
    runner.polisher.rank_context.forward = MethodType(
        _local(
            net.polisher.rank_context.forward.__func__,
            render_poses=dynamic_render,
            prev=prev,
        ),
        runner.polisher.rank_context,
    )
    return runner


def _flatten(x, slot):
    data = {
        k: v
        for k, v in x.items()
        if k not in (*_MESH, "symmetries", "sym_valid", "image_to_crop")
    }
    if "depth" not in data:
        data["depth"] = torch.zeros_like(x["mask"], dtype=torch.float)
    return tree_flatten(
        (
            dict(sorted(data.items())),
            dict(surface=slot["surface"], orders=slot["orders"]),
        )
    )


def _fill(net, x, slot, scope):
    # Same FP32 operations and gather order as the packaged CAD cache.
    temp = templates(x)
    p = x["points"][0].float()
    n = F.normalize(x["normals"][0].float(), dim=-1)
    d = x["diameter"].float().reshape(()).clamp_min(1e-6)
    pos = (p - p.mean(0)) / d
    sample = match._surface(
        net.bank, temp, pos, n, temp["point_rgb"][0], temp["rgb_valid"][0]
    )
    ids = torch.arange(len(p), device=p.device)
    slot["templates"] = temp
    slot["surface"] = tuple(a.index_select(0, ids) for a in sample)
    slot["orders"] = match._orders(pos[:512], n[:512])
    scope.refresh(x, slot)


class _Plan:
    width = 24576

    def __init__(self, tape, views):
        self.tape = tape
        self.views = views

    def start(self, x, padding):
        # Gather every participating query, plus one copy of the
        # indistinguishable queries at the ignored positions of each hypothesis.
        live = ~padding
        first = padding.to(torch.uint8).argmax(1, keepdim=True)
        live.scatter_(1, first, True)
        # These row counts reproduce the FP32 accumulation order on the target
        # hardware. Arbitrary smaller counts can change cuBLAS algorithms.
        # Any unverified layout retains the packaged dense implementation.
        n, p = live.shape
        length = n * p
        k = self.width if n == 128 else 19200 if n == 85 else length
        if n < 64 or k >= length:
            self.idx = None
            return
        # The current model feeds zero values plus the same per-pose descriptor
        # at all ignored points. Check this invariant on every replay.
        representative = x.gather(1, first[..., None].expand(-1, 1, x.size(-1)))
        self.tape.checks.append(((x == representative) | live[..., None]).all())
        order = torch.arange(k, device=live.device)
        self.tape.checks.append(live.sum() <= k)
        self.idx = live.flatten().to(torch.int32).topk(k, sorted=False).indices
        inverse = order.new_zeros(n * p).scatter_(0, self.idx, order).view(n, p)
        self.inverse = torch.where(live, inverse, inverse.gather(1, first)).flatten()


class _RowReplay:
    """Choose the smallest verified layout holding every contributing row."""

    def __init__(self, graphs, rows, output, usage):
        self.graphs = graphs
        self.shapes = tuple(sorted(graphs))
        self.full = self.shapes[-1]
        self.checked = {self.full}
        self.rows = rows
        self.output = output
        self.usage = usage

    def __call__(self):
        n = int(self.rows)
        # The original graph has a device guard for over-capacity inputs.
        # A failed guard discards the entire replay and runs eager inference.
        k = next((size for size in self.shapes if size >= n), self.full)
        self.usage[k] += 1
        self.graphs[k].replay()
        if k not in self.checked:
            # The first use of each smaller shape always returns the full result.
            test = self.output.clone()
            self.graphs[self.full].replay()
            if not torch.equal(test, self.output):
                self.graphs[k] = self.graphs[self.full]
                self.usage["layout_fallback"] += 1
            self.checked.add(k)


class _Rows(_Plan):
    # FP32 projections can change reduction order when only M changes.
    # These tile sizes use the same accumulation as the full reference on
    # the tested GPU. Every captured block verifies this locally at run time.
    _shapes = (10368, 13824, 15360, 19200, 24576)
    _tile = {10368: 3456, 13824: 3456, 15360: 3840, 19200: 3840}

    def _project(self, x, w, b):
        if self.width in (24576, 19200):
            return F.linear(x, w, b)
        out = torch.empty_like(x)
        mid = {10368: 5120, 13824: 6912, 15360: 6912}[self.width]
        torch.addmm(b, x[:mid], w.T, out=out[:mid])
        torch.addmm(b, x[mid:], w.T, out=out[mid:])
        return out

    def _ff(self, ff, x):
        if self.width == 24576:
            return ff(x)
        h = ff[2](ff[1](ff[0](x)))
        out = torch.empty_like(x)
        tile = self._tile[self.width]
        for a, b in zip(h.split(tile), out.split(tile), strict=True):
            torch.addmm(ff[3].bias, a, ff[3].weight.T, out=b)
        return out

    def stack(self, layers, begin):
        normal = self._compute(layers, begin)

        def call(x, context=None, padding=None):
            if (
                not self.tape.record
                or self.views != 1
                or x.shape[0] != 128
                or x.shape[1] not in (256, 257)
            ):
                return normal(x, context, padding)
            with torch.overrides._pop_mode_temporarily():
                if begin:
                    # One representative for all ignored rows of each hypothesis.
                    self.saved_pad = padding
                    self.row_bound = (~padding).sum() + padding.shape[0]
                return self._switch(
                    layers, x, context, padding, self.saved_pad, self.row_bound
                )

        return call

    def _switch(self, layers, x, context, padding, surface_pad, rows):
        """Capture alternative sizes on a private pool with a common output.

        Only one graph executes at a time. No scratch tensor escapes that
        pool. The enclosing capture owns the input, guard and result buffers.
        Alignment uses the same surface mask as the preceding attention.
        """
        tape = self.tape
        if not hasattr(tape, "row_pool"):
            tape.row_pool = torch.cuda.graph_pool_handle()
            tape.usage = Counter()
        buf = torch.empty_like(x)
        ok = torch.empty((), device=x.device, dtype=torch.bool)
        tape.checks.append(ok)
        tape.cut()
        graphs = {}

        def build(width):
            sub = _Rows(SimpleNamespace(checks=[]), 1)
            sub.width = width
            g = torch.cuda.CUDAGraph()
            g.capture_begin(pool=tape.row_pool, capture_error_mode="thread_local")
            try:
                sub.start(x, surface_pad)
                v = sub._compute(layers, False)(x, context, padding)
                buf.copy_(v)
                ok.copy_(torch.stack(sub.tape.checks).all())
            finally:
                g.capture_end()
            return g

        for width in self._shapes:
            graphs[width] = build(width)
        tape.segments.append(_RowReplay(graphs, rows, buf, tape.usage))
        tape.start()
        return buf

    def _compute(self, layers, begin):
        def call(x, context=None, padding=None):
            if begin:
                self.start(x, padding)
            n, p, d = x.shape
            if self.idx is None:
                for m in layers:
                    x = m(x, context, padding)
                return x
            tr = self.inverse.view(n, p).T.flatten()
            mask = torch.zeros_like(padding, dtype=x.dtype).masked_fill_(
                padding, float("-inf")
            )[:, None, None]
            mask = mask.expand(-1, d // 64, -1, -1).contiguous()

            def restore(v):
                return v.index_select(0, tr).view(p, n, d).transpose(0, 1)

            def as_heads(v):
                return v.unflatten(-1, (-1, 64)).transpose(1, 2)

            state = x.flatten(0, 1).index_select(0, self.idx)
            for m in layers:
                att = m.attention
                q = m.norm(state)
                weight, bias = att.in_proj_weight, att.in_proj_bias
                if context is None:
                    q, k, v = F.linear(q, weight, bias).chunk(3, -1)
                    k, v = restore(k), restore(v)
                else:
                    q = self._project(q, weight[:d], bias[:d])
                    kv = m.norm(context).transpose(0, 1)
                    k, v = F.linear(kv, weight[d:], bias[d:]).chunk(2, -1)
                    k, v = k.contiguous().transpose(0, 1), v.contiguous().transpose(
                        0, 1
                    )
                y = F.scaled_dot_product_attention(
                    as_heads(restore(q)), as_heads(k), as_heads(v), attn_mask=mask
                )
                z = y.transpose(1, 2).reshape(n * p, d).index_select(0, self.idx)
                state = state + self._project(z, att.out_proj.weight, att.out_proj.bias)
                state = state + self._ff(m.ff, state)
            return state.index_select(0, self.inverse).view(n, p, d)

        return call

    def replace(self, bank):
        bank = dict(bank.items())
        for k, keys in [
            ("refinement", ["surface", "alignment"]),
            ("verification", ["pool"]),
        ]:
            block = bank[k] = dict(bank[k].items())
            for name in keys:
                block[name] = [self.stack(block[name], name != "alignment")]
        return bank


class _Packed(_Entry):
    def __init__(self, net, data, spec):
        self.inputs = [static(t).copy_(t) for t in data]
        self.req, slot = spec.unflatten(self.inputs)
        self.tape = Tape()
        self.mesh = {}
        self.runner = _runner(net, self.tape, self.mesh, slot)
        packed = _Rows(self.tape, self.req["rgb"].shape[1]).replace(net.bank)
        del self.runner.bank
        self.runner.bank = packed

    def build(self, x, pool):
        ranker = self.runner.ranker
        try:
            return super().build(x, pool)
        finally:
            del ranker.forward


class PackedGraph(Runtime):
    entry_type = _Packed

    def __init__(self, model, *, max_graphs, after, check_every):
        super().__init__(model, max_graphs=max_graphs, after=after)
        if not isinstance(check_every, int) or check_every < 0:
            raise ValueError("check_every must be a nonnegative integer")
        self.check_every = check_every

    def _forward(self, scope, x):
        owner = scope.slots.get(x["points"])
        if (
            owner is None
            or "symmetries" not in x
            or torch.backends.mha.get_fastpath_enabled()
        ):
            return self.orig(x)
        slot = scope.slot(x, self.model.net.bank)
        if slot is None:
            scope.stats["forward_calls"] -= 1
            return self.orig(x)
        if "surface" not in slot:
            self.stats["filled"] += 1
            _fill(self.model.net, x, slot, scope)
        data, spec = _flatten(x, slot)
        key = _signature(data, spec)
        self.count[key] += 1

        def eager():
            scope.stats["forward_calls"] -= 1
            scope.stats["surface_hits"] -= 1
            return self.orig(x)

        if key in self.disabled or self.count[key] < self.after:
            self.stats["eager"] += 1
            return eager()
        if "view_valid" in x and not bool(x["view_valid"].all()):
            self.stats["incomplete"] += 1
            return eager()
        stream = torch.cuda.current_stream(self.dev)
        self.stream.wait_stream(stream)
        result = None
        ref = None
        with torch.cuda.stream(self.stream):
            try:
                if key in self.cache:
                    self.cache.move_to_end(key)
                    result = self.cache[key].run(x, data)
                    self.stats["replays"] += 1
                    if (
                        self.check_every
                        and self.stats["replays"] % self.check_every == 0
                    ):
                        ref = eager()
                        self.stats["verified"] += 1
                        if not _equal(result, ref):
                            self.stats["mismatches"] += 1
                            self.cache.pop(key)
                            self.disabled.add(key)
                            result = ref
                else:
                    if len(self.cache) >= self.max_graphs:
                        self.cache.popitem(last=False)
                        self.stats["evictions"] += 1
                    if not self.cache:
                        self.pool = torch.cuda.graph_pool_handle()
                    ref = eager()
                    entry = self.entry_type(self.model.net, data, spec)
                    trial = entry.build(x, self.pool)
                    if not _equal(ref, trial):
                        raise Rejected("Eager and replay differ")
                    self.cache[key] = entry
                    self.stats["captures"] += 1
                    result = ref
            except Rejected:
                if key not in self.cache:
                    self.disabled.add(key)
                    self.stats["rejected"] += 1
                else:
                    self.stats["guard_fallback"] += 1
                result = ref
        stream.wait_stream(self.stream)
        if result is None:
            return eager()
        for t in tree_flatten(result)[0]:
            if torch.is_tensor(t):
                t.record_stream(stream)
        return result


def enable(model, *, max_graphs=10, after=2, check_every=0):
    """Install a removable FP32-only graph for the released pose network.

    Every new signature must match every reference tensor exactly. The optional
    check_every argument periodically runs an additional eager reference on warm
    replays. A failed comparison disables that signature and returns the eager
    result. A failed dynamic guard re-evaluates the request without compression.
    """
    with model._lock:
        if isinstance(model.net.forward, PackedGraph):
            return model.net.forward
        obj = PackedGraph(
            model, max_graphs=max_graphs, after=after, check_every=check_every
        )
        model.net.forward = obj
        return obj
