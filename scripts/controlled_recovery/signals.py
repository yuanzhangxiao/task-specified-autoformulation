"""Observed and model extrema are independent. Only training projections are fixed."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .design import Step

MODES = ("absolute", "controlled")
RTOL = math.sqrt(math.ulp(1.0))


def project(pair: dict, values: Any, mode: str) -> tuple[Any, Any]:
    """Apply the observed-time linear functionals to levels or tangent arrays.

    Index values[event][sample], including each measured start (zero tangent).
    No predicted value is inspected to choose the landmarks.
    """
    if mode not in MODES:
        raise ValueError("Expected absolute or controlled")
    start = pair["start"]

    def change(index: int, at: int):
        a, b = values[index][at], values[index][start]
        if isinstance(a, (list, tuple, np.ndarray, np.number)):
            return np.subtract(a, b, dtype=float)
        return a - b

    def at(index: int):
        v = change(pair["on"], index)
        return v if mode == "absolute" else v - change(pair["off"], index)

    return at(pair[mode]["peak"]), at(pair["end"])


def _extent(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))


def _summary(
    x: np.ndarray, reference: float, level: float, offset: int, clock: np.ndarray
) -> dict:
    """Test a strict reduction in distance, with a roundoff floor only."""
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite within-event difference")
    peak = int(np.argmax(abs(x)))
    height, tail = float(x[peak]), float(x[-1])
    size = abs(height)
    tol = max(RTOL * max(size, reference), 64 * math.ulp(level))
    ambiguous = size > tol and abs(float(np.max(x)) + float(np.min(x))) <= tol
    direction = 0 if size <= tol or ambiguous else (1 if height > 0 else -1)
    gain = size - abs(tail)
    return {
        "peak": offset + peak,
        "peak_time": float(clock[offset + peak]),
        "height": height,
        "tail": tail,
        "direction": direction,
        "ambiguous": ambiguous,
        "remaining": abs(tail / height) if height else None,
        "gain": gain,
        "tolerance": tol,
        "returns": bool(direction and gain > tol),
    }


def measure(
    step: Step, time: np.ndarray, on: np.ndarray, off: np.ndarray, observed: dict | None
) -> dict:
    """Read departures on the held interval only, up to the last pre-release knot."""
    a, b = step.start, step.end + 1
    held = slice(step.plateau, b)
    on_level = _extent(on[a:b])
    level = max(on_level, _extent(off[a:b]))
    pre = slice(None, a + 1)
    with np.errstate(over="raise", invalid="raise"):
        gap = _extent(on[pre] - off[pre])
        pre_level = max(_extent(on[pre]), _extent(off[pre]))
        span = max(_extent(on[pre] - on[a]), _extent(off[pre] - off[a]))
        absolute = on[held] - on[a]
        background = off[held] - off[a]
        controlled = absolute - background
    result = {
        "prefix_gap": gap,
        "common_prefix": gap <= max(RTOL * span, 64 * math.ulp(pre_level)),
        "control_tail": float(background[-1]),
    }
    for mode, x in zip(MODES, (absolute, controlled), strict=True):
        ref = abs(observed[mode]["height"]) if observed else 0.0
        if mode == "controlled":
            ref = max(ref, _extent(absolute), _extent(background))
        scale = level if mode == "controlled" else on_level
        result[mode] = _summary(x, ref, scale, step.plateau, time)
    return result


def objections(signals: dict, observed: dict | None = None) -> list[str]:
    """Distinguish missing responses, sign ambiguity, direction and return."""
    problems = [] if signals["common_prefix"] else ["different_pre_step_history"]
    for mode in MODES:
        shape = signals[mode]
        if not shape["direction"]:
            why = "ambiguous_direction" if shape["ambiguous"] else "flat"
            problems.append(f"{mode}_{why}")
            continue
        if observed and shape["direction"] != observed[mode]["direction"]:
            problems.append(f"{mode}_opposite_direction")
        if not shape["returns"]:
            problems.append(f"{mode}_no_return")
    if signals["absolute"]["direction"] * signals["controlled"]["direction"] < 0:
        problems.append("discordant_directions")
    return problems
