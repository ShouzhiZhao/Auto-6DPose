"""Capture static CUDA regions and keep host-checked decomposition routines eager.

The capture plan is specific to the pinned inference graph. PyTorch's
TorchFunctionMode preserves the original dispatcher and GEMM choices. This
is not a generic tracer for other models or arbitrary training branches.
"""

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map
from collections import Counter


class Rejected(Exception):
    """A guard failed. Re-evaluate the untouched input in eager mode."""


def static(t):
    return torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype)


def copy(d, s):
    if isinstance(s, tuple):
        for i, j in zip(d, s, strict=True):
            i.copy_(j)
    else:
        d.copy_(s)


class Tape(TorchFunctionMode):
    def __init__(self):
        self.segments = []
        self.calls = Counter()
        self.constants = []
        self.checks = []
        self.pool = None
        self.graph = None
        self.record = False

    def cut(self):
        if self.graph is not None:
            self.graph.capture_end()
            self.segments.append(self.graph)
            self.graph = None

    def start(self):
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")

    def action(self, fn, *a, **kw):
        self.calls[fn.__name__] += 1
        if not self.record:
            out = fn(*a, **kw)
            if isinstance(out, tuple):
                self.constants.append(tuple(static(t) for t in out))
            else:
                self.constants.append(static(out))
            return out
        self.cut()
        buf = next(self.read)

        def perform():
            copy(buf, fn(*a, **kw))

        self.segments.append(perform)
        self.start()
        return buf

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        k = func.__name__
        if k in ("linalg_eigh", "linalg_eigvalsh", "linalg_svd", "linalg_svdvals"):
            return self.action(func, *args, **kw)
        if k in ("linalg_solve", "linalg_inv"):
            f = torch.linalg.solve_ex if k == "linalg_solve" else torch.linalg.inv_ex
            y, info = f(*args, **kw)
            self.checks.append((info == 0).all())
            return y
        if k in ("tensor", "new_tensor", "as_tensor"):
            if self.record:
                return next(self.read)
            out = func(*args, **kw)
            self.constants.append(out)
            return out
        if k == "__bool__":
            if self.record:
                expected = next(self.read)
                self.checks.append(args[0].reshape(()) == expected)
                return expected
            val = func(*args, **kw)
            self.constants.append(val)
            return val
        if k in ("__getitem__", "__setitem__"):
            x, idx = args[:2]
            if (
                k == "__getitem__"
                and torch.is_tensor(idx)
                and idx.ndim == 0
                and idx.dtype == torch.long
            ):
                return torch.index_select(x, 0, idx.reshape(1)).squeeze(0)
            if isinstance(idx, tuple):
                items = idx
            else:
                items = (idx,)
            if any(
                isinstance(q, (tuple, list))
                or torch.is_tensor(q)
                and q.dtype == torch.bool
                for q in items
            ):
                new = []
                for q in items:
                    if isinstance(q, (tuple, list)):
                        if self.record:
                            t = next(self.read)
                        else:
                            t = torch.as_tensor(q, dtype=torch.long, device=x.device)
                            self.constants.append(t)
                        q = t
                    elif torch.is_tensor(q) and q.dtype == torch.bool:
                        if q.ndim != 1:
                            raise RuntimeError("bool index")
                        if self.record:
                            ref, t = next(self.read)
                            self.checks.append((ref == q).all())
                        else:
                            t = torch.where(q)[0]
                            self.constants.append((q.clone(), t))
                        q = t
                    new.append(q)
                args = (x, tuple(new) if isinstance(idx, tuple) else new[0], *args[2:])
            if (
                k == "__setitem__"
                and type(args[2]) in (int, float, bool)
                and all(isinstance(q, slice) for q in items)
            ):
                x[idx].fill_(args[2])
                return None
        return func(*args, **kw)

    def warm(self, fn):
        self.record = False
        self.constants = []
        self.calls.clear()
        self.checks.clear()
        with self:
            y = fn()
        return y

    def capture(self, fn, pool=None):
        self.record = True
        self.read = iter(self.constants)
        self.pool = pool or torch.cuda.graph_pool_handle()
        self.calls.clear()
        self.checks.clear()
        self.start()
        try:
            with self:
                out = fn()
            self.valid = torch.stack(self.checks).all()
            self.outputs = out
        finally:
            self.cut()
        assert next(self.read, None) is None

    def play(self):
        for op in self.segments:
            if isinstance(op, torch.cuda.CUDAGraph):
                op.replay()
            else:
                op()
        if not bool(self.valid):
            raise Rejected("branch or linalg guard failed")
        return tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, self.outputs)
