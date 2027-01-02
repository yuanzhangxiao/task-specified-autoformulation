"""Paired excursion measurements for evaluation only, including rival peaks."""

from __future__ import annotations

from math import fsum, isfinite, sqrt

import numpy as np

from scripts.graph_completion import effects
from scripts.information_revision import comparison


def competitor(a: np.ndarray, radius: float):
    """Split *post-start* samples at the midpoint. Never count absence as timing."""
    size = len(a) - 1
    if size < 2 or not np.isfinite(a).all() or a[0] != 0 or radius < 0:
        raise ValueError("Need two finite post-start samples and zero baseline")
    h = size // 2
    x = np.abs(a[1:])
    x1, x2 = x[:h], x[h:]
    left, right = float(max(x1)), float(max(x2))
    peak = max(left, right)
    winning, other = (x1, right) if left >= right else (x2, left)
    # Exact squared distance (infimum for strict swaps): choose the common
    # cap by averaging in magnitudes that still exceed the current cap.
    cap = other
    count = 1
    for v in sorted(winning, reverse=True):
        if v <= cap:
            break
        cap += (v - cap) / (count + 1)
        count += 1
    limit = (
        (cap - other) ** 2 + fsum(max(float(v - cap), 0.0) ** 2 for v in winning)
    ) / size
    return {
        "early": left,
        "late": right,
        "half": 0 if peak <= 2 * radius else 1 if left >= right else 2,
        "close": bool(abs(left - right) <= max(2 * radius, 0.05 * peak)),
        "margin": abs(left - right),
        "swap_floor": float(limit),
    }


def comparison_row(actual, forecast, times, radius, variance):
    """Distinguish correct sign at the reference sample from sign of the winner."""
    if not (isfinite(variance) and variance > 0 and isfinite(radius)) or not all(
        np.diff(times) > 0
    ):
        raise ValueError("Invalid spread or grid")
    x = np.asarray(actual, float)
    y = np.asarray(forecast, float)
    a, b = competitor(x, radius), competitor(y, radius)
    v = effects.peak(x, y, times, radius)
    both = v["observed"] and v["visible"]
    flip = both and a["half"] != b["half"]
    nmse = float(np.mean(np.square(y[1:] - x[1:])) / variance)
    lower = a["swap_floor"] / variance
    if flip and nmse < lower - 1e-12 * max(1.0, lower):
        raise ArithmeticError("A peak switch exceeds its available error budget")
    delta = abs(v["predicted_peak"]) - abs(v["observed_peak"])
    relative = abs(v["lag"]) / (times[-1] - times[0]) if both else None
    return v | {
        "nmse": nmse,
        "magnitude_sd": abs(delta) / sqrt(variance),
        "winning_sign": bool(v["observed_peak"] * v["predicted_peak"] > 0)
        if both
        else None,
        "direction_at_peak": v["label"] == "same" if v["observed"] else None,
        "absolute_steps": abs(v["steps"]) if both else None,
        "relative_time": relative,
        "observed_half": a["half"],
        "fitted_half": b["half"],
        "gap_sd": a["margin"] / sqrt(variance),
        "fitted_gap_sd": b["margin"] / sqrt(variance),
        "near": a["close"],
        "fitted_near": b["close"],
        "clear_flip": flip and not a["close"] and not b["close"],
        "flip": flip,
        "floor_for_swap": lower,
    }


def measurements(rows: list[dict], truth: dict, responses: dict):
    """Score every single trajectory and both edges of each intervention axis."""
    variance = comparison.variances(rows)
    metrics = comparison.scores(responses, truth, variance)
    radii = effects.radii(rows, variance)
    time = responses["0"]["forecast"]["curve"]["time"]
    forecasts = [responses[s]["forecast"] for s in comparison.SLOTS]
    records = []

    def one(tgt, axis, label, u, v, delivered, public_error):
        result = comparison_row(u, v, time, radii[tgt], variance[tgt])
        if abs(public_error - result["nmse"]) > 1e-10 * max(1.0, public_error):
            raise ValueError("Pointwise score failed to reproduce")
        primary = not any(f["curve"]["fallback"] for f in delivered)
        records.append(
            {
                "axis": axis,
                "pair": label,
                "target": tgt,
                "primary": primary,
                "one_service": len({f["served"] for f in delivered}) == 1,
                **result,
            }
        )

    for target, observed in truth.items():
        actual = np.asarray(observed, float)
        y = np.asarray([v["curve"]["targets"][target] for v in forecasts], float)
        for slot in comparison.SLOTS:
            i = int(slot)
            one(
                target,
                "level",
                slot,
                actual[i] - actual[i, 0],
                y[i] - y[i, 0],
                [forecasts[i]],
                metrics["events"][slot]["targets"][target],
            )
        for axis, pairs in comparison.PAIRS.items():
            for lo, hi in pairs:
                label = lo + "-" + hi
                i, j = int(lo), int(hi)
                one(
                    target,
                    axis,
                    label,
                    actual[j] - actual[i],
                    y[j] - y[i],
                    [forecasts[i], forecasts[j]],
                    metrics["effects"][axis]["pairs"][label][target],
                )
    return metrics, records
