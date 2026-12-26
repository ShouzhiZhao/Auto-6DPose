"""Private CUDA replay shared by Standard and Fast across sizes and camera layouts."""

from copy import copy
from types import SimpleNamespace

from tools.crop_size import validate_crop_size


def network(engine, frame):
    return request_network(engine, frame.crop_size, len(frame.rows))


def request_network(engine, crop_size, requests):
    """Return a runner while the caller holds the engine's inference lock.

    Keep the ordinary network unchanged. An explicitly installed forward, for
    example the benchmark runner, takes precedence over this private cache.
    """
    validate_crop_size(crop_size)
    if (
        not engine.precision_graph
        or engine.runtime is None
        or requests <= 0
        or "forward" in vars(engine.net)
    ):
        return engine.net
    graph = engine._rgbd_graph
    if graph is None:
        # A one-off call for one mask is faster without graph construction.
        engine._rgbd_requests += requests
        if engine._rgbd_requests < 4:
            return engine.net
        from .packed_runtime import enable

        # Share the frozen modules, tensors, model lock and immutable CAD cache.
        # Only the private shell receives the replay hook.
        proxy = SimpleNamespace(
            net=copy(engine.net),
            device=engine.device,
            runtime=engine.runtime,
            _lock=engine._lock,
        )
        graph = enable(proxy, max_graphs=engine.graph_cache_size, check_every=64)
        engine._rgbd_graph = graph
    return graph.model.net
