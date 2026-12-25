"""Check thin axially symmetric CAD geometry before considering new prompts."""

import math
import torch
from torch.nn import functional as F


def _disk(vertices, tex, info):
    # Don't approximate a rotationally symmetric cup, gear, or threaded part
    # as a washer. Both outer lips and, if present, both inner lips must span
    # the circle. Use the actual CAD centre, not the assumed object origin.
    sym = info.get("symmetries_continuous", ())
    if len(sym) != 1 or tex or len(vertices) < 36:
        return None
    v = vertices.float()
    axis = F.normalize(v.new_tensor(sym[0]["axis"]), dim=0)
    base = v.new_tensor(sym[0].get("offset", [0, 0, 0]))
    axial = (v - base) @ axis
    lo, hi = axial.amin(), axial.amax()
    h = float(hi - lo)
    radial = v - base - axial[:, None] * axis
    radii = radial.norm(dim=-1)
    r = float(radii.max())
    if not 0 < h < 0.28 * r:
        return None
    if (
        float(
            (torch.minimum((axial - lo).abs(), (hi - axial).abs()) < 0.03 * h)
            .float()
            .mean()
        )
        < 0.92
    ):
        return None
    inner = float(radii.min())
    if inner < 0.08 * r:
        inner = 0.0
    if inner > 0.74 * r:
        return None
    x = F.normalize(
        torch.linalg.cross(axis, torch.eye(3, device=v.device)[axis.abs().argmin()]),
        dim=0,
    )
    y = torch.linalg.cross(axis, x)
    sector = (
        torch.floor(torch.atan2(radial @ y, radial @ x) * (18.0 / math.pi)).long() % 36
    )
    for z in (lo, hi):
        for radius in ([r, inner] if inner else [r]):
            use = ((axial - z).abs() < 0.03 * h) & ((radii - radius).abs() < 0.018 * r)
            if len(torch.unique(sector[use])) < 24:
                return None
    center = base + 0.5 * (lo + hi) * axis
    return center, axis, x, y, r, h, inner
