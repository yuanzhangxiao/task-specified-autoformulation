"""Training-only protection of a paired response before a downstream extremum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.input_contrast_revision import POLICY

# Reuse the amplitude tolerance as an exploratory ceiling, with a stricter
# primary test against the actual incumbent. The allowance is in fractions of
# the observed integral. Neither threshold estimates measurement uncertainty.
CEILING = POLICY["max_relative_peak_error"]
ALLOWANCE = 1e-5
MIN_NET_FRACTION = 0.25


def _parts(weights: np.ndarray, y: np.ndarray) -> dict:
    """Trapezoid rule on the sampled signed, positive and negative contrasts."""
    if y.shape != weights.shape or not np.isfinite(y).all():
        raise ValueError("Invalid area samples")
    return {
        "signed": float(weights @ y),
        "positive": float(weights @ np.maximum(y, 0)),
        "negative": float(weights @ np.minimum(y, 0)),
    }


@dataclass(frozen=True)
class Area:
    """Frozen training window in both event-local and concatenated coordinates."""

    channel: int
    samples: slice
    on: slice
    off: slice
    weights: np.ndarray
    observed: float
    limit: float

    def measure(self, difference: np.ndarray) -> dict:
        """Score on-minus-off predictions in physical units on the public grid."""
        result = _parts(self.weights, difference[self.samples])
        error = abs(result["signed"] / self.observed - 1)
        return result | {
            "relative_error": error,
            "preserved": error <= self.limit,
            "within_ceiling": error <= CEILING,
        }

    def slacks(self, residual: np.ndarray) -> np.ndarray:
        """Two linear inequalities on native-unit error and its derivatives."""
        delta = (self.weights / self.observed) @ residual
        rows = np.stack((delta, -delta))
        rows[:, 0] += self.limit - ALLOWANCE / 2
        if not np.isfinite(rows).all():
            raise ArithmeticError("Nonfinite response-area constraint")
        return rows


def prepare(engine, timing: dict, downstream: str) -> tuple[Area | None, dict]:
    """Use the input schedule and observed stock response to fix both endpoints."""
    pair = timing["conflict"]
    name = pair["target"]
    matches = [
        p
        for p in schedule_pairs(engine.train, pair["driver"])
        if all(p[k] == pair[k] for k in ("on", "off", "start"))
    ]
    if len(matches) != 1 or matches[0]["changed_auxiliaries"] or downstream == name:
        raise ValueError("Expected a matched upstream comparison")
    offsets = {}
    offset = 0
    for row in engine.rows:
        offsets[row.trajectory_id] = (offset, row)
        offset += len(row.time)
    a, on = offsets[pair["on"]]
    b, off = offsets[pair["off"]]
    start = pair["start"]
    stock = abs(np.subtract(on.targets[downstream], off.targets[downstream])[start:])
    end = start + int(np.argmax(stock))
    t = np.asarray(on.time[start : end + 1], dtype=float)
    info = {
        "target": name,
        "downstream": downstream,
        "on": pair["on"],
        "off": pair["off"],
        "driver": pair["driver"],
        "start_time": float(t[0]),
        "end_time": float(t[-1]),
        "ceiling": CEILING,
        "allowance": ALLOWANCE,
        "min_net_fraction": MIN_NET_FRACTION,
    }
    if (
        len(t) < 3
        or end == len(on.time) - 1
        or np.count_nonzero(stock == stock.max()) != 1
    ):
        return None, info | {"status": "unresolved_extremum"}
    dt = np.diff(t)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Expected a finite increasing time grid")
    weights = (np.r_[0, dt] + np.r_[dt, 0]) / 2
    sample = slice(start, end + 1)
    signal = np.subtract(on.targets[name], off.targets[name])[sample]
    obs = _parts(weights, signal)
    info["observed"] = obs
    net = abs(obs["signed"])
    floor = POLICY["signal_floor_sd"] * engine.scales[name] * (t[-1] - t[0])
    if net <= max(floor, MIN_NET_FRACTION * (obs["positive"] - obs["negative"])):
        return None, info | {"status": "weak_or_cancelling"}
    predicted = {r["trajectory_id"]: r["predicted"][name] for r in timing["curves"]}
    prior = _parts(
        weights, np.subtract(predicted[pair["on"]], predicted[pair["off"]])[sample]
    )
    error = abs(prior["signed"] / obs["signed"] - 1)
    info["reference"] = prior | {"relative_error": error}
    if error > CEILING:
        return None, info | {"status": "upstream_already_inaccurate"}
    limit = min(CEILING, error + ALLOWANCE)
    return Area(
        engine.names.index(name),
        sample,
        slice(a + start, a + end + 1),
        slice(b + start, b + end + 1),
        weights,
        obs["signed"],
        limit,
    ), info | {"status": "protected", "limit": limit}
