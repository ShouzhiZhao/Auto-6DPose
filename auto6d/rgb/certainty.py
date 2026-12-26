"""Estimate sensitivity of a shared scale to removing any one CAD.
The leave-one-out unit is a physical model, not a mask, instance, crop or pixel.
"""

import math
import numpy as np


def transfer(trace):
    groups = list(trace["samples"].values())
    if len(groups) < 3 or trace["sources"] < 3:
        return 0.0

    def estimate(groups):
        x = np.sort(np.concatenate(groups))
        med = np.median(x)
        width = max(0.005, 2.25 * np.median(abs(x - med)))
        return np.clip(x, med - width, med + width).mean()

    n = len(groups)
    val = estimate(groups)
    splits = [estimate(groups[:i] + groups[i + 1 :]) for i in range(n)]
    noise = math.sqrt(n - 1) * np.std(splits)
    if min(x * val for x in splits) <= 0 or abs(val) < 1.96 * noise:
        return 0.0
    if trace["photo"] * val > 0 and abs(trace["photo"]) > 0.004:
        return 0.0
    return 1.0


def camera_bias(trace):
    ids = sorted(trace["samples"])
    measured = trace["photo"]
    # Trim synthetic outliers using the robust dispersion across the visible CADs.
    samples = [e for k in ids for e in trace["samples"][k]]
    if len(samples) < 16:
        return None
    a = np.array(samples)
    median = np.median(a)
    mad = np.median(np.abs(a - median))
    width = max(0.005, 2.25 * mad)
    mu = np.clip(a, median - width, median + width).mean()
    var = 0.0008**2 + mad**2 / len(a)
    correction = -7.5 * mu**3 / (mu**2 + var)
    # Do not impose shared scale when there is credible contrary photo evidence.
    if measured * correction < 0 and abs(measured) > 0.004:
        return None
    return float(np.clip(correction, -0.04, 0.04))


def signed_bias(trace):
    """Estimate direction from sign votes and magnitude from median absolute
    calibrated errors. No single model can dominate through repeated masks."""
    if trace["sources"] < 3:
        return None
    bias = [float(np.median(values)) for values in trace["samples"].values()]
    if len(bias) < 3:
        return None
    margin = -float(np.sign(bias).sum())
    z = abs(margin) / math.sqrt(len(bias))
    if z <= 1.0:
        return None
    value = math.copysign(min(0.04, 7.5 * float(np.median(np.abs(bias)))), margin)
    return value, min(1.0, (z - 1.0) * 2.0)


def finalize(rows, trace, ownership):
    """Rank with a visibility-aware overlap penalty and update the same center ray.
    Evaluate all frame-level quantities once. Weak evidence keeps the local pose.
    """
    shared = camera_bias(trace) if transfer(trace) else None
    directional = signed_bias(trace)
    photo = trace["photo"]
    table = trace["biases"]
    out = []
    for p, q, g in zip(rows, ownership, trace["measurements"], strict=True):
        score = p["score"] * math.exp(float(q[2]))
        o = p["obj_id"]
        t = np.array(p["t"])
        ray = np.asarray(g[:3])
        if o in trace["samples"]:
            a, b = table["observed"][o], table["supported"][o]
            current = table["local"][o]
            if a * b > 0 and (a + b) * photo > 0:
                coefficient = abs(np.median([a, b, 1.5 * photo]))
                current = np.sign(a + b) * min(
                    0.04, 0.70 * np.hypot(a, b) / math.sqrt(2) + 0.30 * coefficient
                )
            if shared is not None:
                t = t + ray * math.expm1(shared - current)
                current = shared
            if directional is not None:
                value, weight = directional
                if shared is None and a * b > 0 and (a + b) * photo > 0:
                    current = math.copysign(
                        min(
                            0.04,
                            0.70 * math.hypot(a, b) / math.sqrt(2)
                            + 0.30 * float(coefficient),
                        ),
                        a + b,
                    )
                t = t + ray * math.expm1(weight * (value - current))
        out.append(dict(p, t=t.tolist() if t[2] > 0 else p["t"], score=score))
    return out, dict(
        scale_consensus=shared is not None,
        scale_vote=directional,
        contested=int((ownership[:, 2] < -0.1).sum()),
    )
