"""Forecasts that need no model: training curves scaled, shifted or extrapolated.

A withheld consequence is evidence of discovery only where these controls fail.
Each control reads clean training runs and the commanded schedule of the held-out
event, nothing else. Its forecast is scored by exactly the rules used for a method.

* ``superposition`` adds scaled and shifted copies of one training response. A pulse
  whose width is a multiple of the training pulse is built from pulse responses;
  any other pulse is the difference of two step responses.
* ``moved_release`` replays a training reduction, holds the output at its release
  and continues from there at the new release.
* ``rate_extrapolation`` extrapolates two training ramps linearly in their rate.
* ``nearest`` repeats the closest training event unchanged.
"""

from __future__ import annotations

import numpy as np

from autoformalism.benchmarks.expansion.events import KNOTS, Event
from autoformalism.benchmarks.expansion.scoring import Claim
from autoformalism.benchmarks.expansion.simulate import Run
from autoformalism.benchmarks.expansion.systems import System


def _pieces(shape: dict) -> list[tuple[int, int | None, float]]:
    """Command as (first knot, end knot or None, amplitude) rectangles."""
    kind = shape["kind"]
    if kind == "constant" and not shape.get("value"):
        return []
    if kind == "pulse":
        raw = [(shape["start"], shape["end"], shape["amplitude"])]
    elif kind == "pulses":
        raw = [tuple(p) for p in shape["pulses"]]
    elif kind == "step":
        raw = [(shape["start"], None, shape["amplitude"])]
    else:
        raise ValueError(f"no superposition for shape {kind}")
    return [
        (round(a * 10), None if b is None else round(b * 10), float(v))
        for a, b, v in raw
    ]


def _delayed(response: np.ndarray, shift: int) -> np.ndarray:
    """Response moved by whole knots, zero before it starts and held at its end."""
    if shift >= 0:
        return np.r_[np.zeros(shift), response[: len(response) - shift]]
    return np.r_[response[-shift:], np.full(-shift, response[-1])]


def _superposition(system, claim, event, run, training) -> np.ndarray:
    lookup = {e.event_id: e for e in training}
    rest = run.output(claim.output, "train_zero")
    total = rest.copy()
    for i, quantity in enumerate(system.inputs):
        for start, stop, amplitude in _pieces(event.shapes[i]):
            pulse_id, step_id = claim.simple_control["sources"][quantity.key]
            a, b, size = _pieces(lookup[pulse_id].shapes[i])[0]
            unit = (run.output(claim.output, pulse_id) - rest) / size
            width = b - a
            if stop is not None and (stop - start) % width == 0:
                for j in range((stop - start) // width):
                    total += amplitude * _delayed(unit, start + j * width - a)
                continue
            a, _, size = _pieces(lookup[step_id].shapes[i])[0]
            unit = (run.output(claim.output, step_id) - rest) / size
            total += amplitude * _delayed(unit, start - a)
            if stop is not None:
                total -= amplitude * _delayed(unit, stop - a)
    return total


def _moved_release(claim, event, run, training) -> np.ndarray:
    source = next(e for e in training if e.event_id == claim.simple_control["source"])
    (a, old, amplitude) = _pieces(source.shapes[0])[0]
    (start, new, size) = _pieces(event.shapes[0])[0]
    if (a, amplitude) != (start, size) or new < old:
        raise ValueError("the source must share onset and size and release earlier")
    y = run.output(claim.output, source.event_id)
    return np.r_[y[:old], np.full(new - old, y[old]), y[old : KNOTS - (new - old)]]


def _rate_extrapolation(claim, event, run, training) -> np.ndarray:
    lookup = {e.event_id: e for e in training}
    low, high = claim.simple_control["sources"]
    slow, fast = (lookup[k].shapes[0]["rate"] for k in (low, high))
    a, b = run.output(claim.output, low), run.output(claim.output, high)
    return b + (event.shapes[0]["rate"] - fast) / (fast - slow) * (b - a)


def forecast(
    system: System, claim: Claim, event: Event, run: Run, training: list[Event]
) -> dict:
    """A complete forecast of the claim's event and control from training curves."""
    kind = claim.simple_control["kind"]
    if kind == "superposition":
        y = _superposition(system, claim, event, run, training)
    elif kind == "moved_release":
        y = _moved_release(claim, event, run, training)
    elif kind == "rate_extrapolation":
        y = _rate_extrapolation(claim, event, run, training)
    elif kind == "nearest":
        y = run.output(claim.output, claim.simple_control["source"])
    else:
        raise ValueError(f"unknown simple control {kind}")
    rest = run.output(claim.output, "train_zero")
    return {
        claim.event: {"time": run.time, "targets": {claim.output: y}},
        claim.control: {"time": run.time, "targets": {claim.output: rest}},
    }
