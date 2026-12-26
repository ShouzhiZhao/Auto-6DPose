"""Per-engine strict-FP32 graph replay for the released pose network."""

from abc import ABC, abstractmethod
from collections import Counter, OrderedDict

import torch
from torch.utils._pytree import tree_flatten
from tools.inference_cache import active
from .tape import Rejected


def _equal(a, b):
    l, s = tree_flatten(a)
    r, t = tree_flatten(b)
    if s != t:
        return False
    checks = []
    for x, y in zip(l, r, strict=True):
        if torch.is_tensor(x):
            if not torch.is_tensor(y) or (x.dtype, x.shape, x.device) != (
                y.dtype,
                y.shape,
                y.device,
            ):
                return False
            checks.append((x == y).all())
        elif x != y:
            return False
    return bool(torch.stack(checks).all())


_MESH = ("vertices", "faces", "texture", "uv_map", "vertex_rgb")


class _Entry:
    """Capture and replay the prepared runner and its static input buffers."""

    def build(self, x, pool):
        fn = lambda: self.runner(self.req)
        self.mesh.update(x)
        try:
            y = self.tape.warm(fn)
            self.tape.capture(fn, pool)
            z = self.tape.play()
            if not _equal(y, z):
                raise Rejected("Trace and graph differ")
            return z
        finally:
            self.mesh.clear()
            del self.runner.backbone
            del self.runner.polisher.solve
            del self.runner.polisher.rank_context.forward
            del self.runner

    def run(self, x, data):
        self.mesh.update(x)
        try:
            for a, b in zip(self.inputs, data, strict=True):
                a.copy_(b)
            return self.tape.play()
        finally:
            self.mesh.clear()


def _signature(data, spec):
    return (
        spec,
        tuple(
            (
                tuple(t.shape),
                tuple(s if n > 1 else 0 for n, s in zip(t.shape, t.stride())),
                t.dtype,
                t.device,
            )
            for t in data
        ),
    )


class Runtime(ABC):
    """Strict FP32 only. Use one engine on one physical GPU with one serialized stream."""

    def __init__(self, m, max_graphs=10, after=2):
        if (
            m.net.training
            or m.net.provenance.get("state_sha256")
            != "00479caf95dd4864e5ce480a0fc5f68b4a15de5d45b4042069285944f6fd219a"
            or m.runtime is None
        ):
            raise ValueError("Expected the released model and optimize=True")
        if max_graphs < 1 or after < 1:
            raise ValueError("Expected positive graph limits")
        self.model = m
        self.orig = m.net.forward
        self.max_graphs = max_graphs
        self.after = after
        self.cache = OrderedDict()
        self.disabled = set()
        self.count = Counter()
        self.stats = Counter()
        self.dev = torch.device(m.device)
        self.stream = torch.cuda.Stream(device=self.dev)
        self.pool = torch.cuda.graph_pool_handle()

    def clear(self):
        with self.model._lock:
            self.stream.synchronize()
            self.cache.clear()
            self.disabled.clear()
            self.count.clear()
            self.pool = torch.cuda.graph_pool_handle()

    def disable(self):
        with self.model._lock:
            if self.model.net.forward is self:
                del self.model.net.forward
            self.clear()

    def __call__(self, x, *args, **kw):
        scope = active()
        if (
            args
            or kw
            or scope is None
            or scope.owner is not self.model.runtime
            or not torch.is_inference_mode_enabled()
            or self.model.net.training
            or torch.is_autocast_enabled()
            or torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cudnn.allow_tf32
            or not x["rgb"].is_cuda
            or x["rgb"].device != self.dev
        ):
            return self.orig(x, *args, **kw)
        with self.model._lock:
            return self._forward(scope, x)

    @abstractmethod
    def _forward(self, scope, x):
        """Apply the specialization after the shared inference guards."""
