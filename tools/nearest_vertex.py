"""Triton kernel for nearest-vertex search during ICP."""

import triton
import triton.language as tl


@triton.jit
def _closest(points, live, vertices, result, n, block: tl.constexpr):
    """Exact nearest vertex under a strict 32 mm radius."""
    row = tl.program_id(0)
    if tl.load(live + row):
        x = tl.load(points + 3 * row)
        y = tl.load(points + 3 * row + 1)
        z = tl.load(points + 3 * row + 2)
        offsets = tl.arange(0, block)
        best = tl.full((block,), 1024.0, tl.float64)
        idx = tl.full((block,), 2147483647, tl.int32)
        for start in tl.range(0, n, block):
            j = start + offsets
            a = tl.load(vertices + j, j < n, 0.0) - x
            b = tl.load(vertices + n + j, j < n, 0.0) - y
            c = tl.load(vertices + 2 * n + j, j < n, 0.0) - z
            d = a * a + b * b + c * c
            improve = (d < best) & (j < n)
            idx = tl.where(improve, j, idx)
            best = tl.where(improve, d, best)
        minimum = tl.min(best, axis=0)
        chosen = tl.min(tl.where(best == minimum, idx, 2147483647), axis=0)
        tl.store(result + row, tl.where(chosen < n, chosen, -1))
    else:
        tl.store(result + row, -1)
