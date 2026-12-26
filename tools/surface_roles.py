"""Route the fixed CAD roles and cache canonical surface features per model."""

from types import FunctionType

from torch.nn import functional as F

from pose6d import pose_solver as solver, matching


def _local(fn, **bindings):
    """Resolve dependencies in a private namespace; module globals stay immutable."""
    if not set(bindings) <= set(fn.__code__.co_names):
        raise RuntimeError("Changed pose network role contract")
    result = FunctionType(
        fn.__code__,
        {**fn.__globals__, **bindings},
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def _rig(x, features):
    g = solver._rig(x, features)
    roles = features["role_ids"]
    g["canonical_X"] = g["X"]
    for k in ("points", "n", "X"):
        g[k] = g[k].index_select(0, roles)
    return g


def _dedup(g, *args):
    return solver._dedup(dict(g, X=g["canonical_X"]), *args)


def match_roles(bank, x, roles, *, slot=None):
    # Surface and image encoding receive canonical coordinates and normals.
    # The peak search and attributes receive the same role order.
    points = x["points"][0].float()
    normals = F.normalize(x["normals"][0].float(), dim=-1)
    d = x["diameter"].float().reshape(()).clamp_min(1.0e-6)
    pos = (points - points.mean(0)) / d
    subset = roles[:512]
    anchor_pos = pos.index_select(0, subset)
    anchor_n = normals.index_select(0, subset)

    def surface(m, templates, p, n, rgb, valid):
        if slot is not None and "surface" in slot:
            return slot["surface"]
        tokens, frac = matching._surface(m, templates, p, n, rgb, valid)
        result = tokens.index_select(0, roles), frac.index_select(0, roles)
        if slot is not None:
            slot["surface"] = result
        return result

    def orders(p, n):
        if slot is None:
            return matching._orders(anchor_pos, anchor_n)
        if "orders" not in slot:
            slot["orders"] = matching._orders(anchor_pos, anchor_n)
        return slot["orders"]

    def attributes(peaks, sensor, p, n, *rest):
        return matching._attributes(peaks, sensor, anchor_pos, anchor_n, *rest)

    call = _local(
        matching.match,
        _surface=surface,
        _orders=orders,
        _attributes=attributes,
    )
    features = call(bank, x)
    features["role_ids"] = roles
    return features
