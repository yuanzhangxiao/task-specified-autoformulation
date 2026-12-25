"""When must input memory involve a state distinct from a scalar endpoint?

On any interval of identical supplied signals, a target carrying all its
own memory obeys the same scalar ODE in both events. Uniqueness precludes
a strict order reversal. The result requires deterministic common evolution,
known starts and controls, explicit single-valued readouts, and no resets.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.stats import norm

from scripts.graph_release import contrasts
from scripts.graph_release.topology import Clause, Fact


@dataclass(frozen=True)
class Crossing:
    clause: Clause
    pair: tuple[str, str]
    target: str
    interval: tuple[float, float]
    times: tuple[float, float]
    differences: tuple[float, float]

    @property
    def radius(self) -> float:
        """Any common absolute error strictly below this forces the reversal."""
        return min(-self.differences[0], self.differences[1]) / 2

    def report(self) -> dict:
        return {
            "any_of": sorted(self.clause),
            "pair": self.pair,
            "target": self.target,
            "common_interval": self.interval,
            "time_min_max": self.times,
            "left_minus_right": self.differences,
            "minimum_worst_error": self.radius,
        }


def _intervals(indices: tuple[int, ...]) -> Iterator[tuple[int, int]]:
    """Never bridge intervening unmatched knots."""
    start = last = indices[0]
    for i in indices[1:]:
        if i != last + 1:
            if last > start:
                yield start, last
            start = i
        last = i
    if last > start:
        yield start, last


def _extreme(x, z, start, diff, selector):
    """Disambiguate equal rounded differences exactly."""
    indices = np.flatnonzero(diff == selector(diff))
    return selector(
        (Fraction(float(x[k])) - Fraction(float(z[k])), int(k)) for k in start + indices
    )


def bounded(rows: list[dict], errors: dict[str, float]) -> tuple[Crossing, ...]:
    """Strongest simultaneous reversal for each disjunction of delayed paths.

    If multiple exogenous histories differ, only their disjunction is justified.
    Matched knot intervals imply matched continuous piecewise-linear controls.
    """
    contrasts.check_scale(rows, errors, positive=False)
    best: dict[Clause, tuple[Fraction, Crossing]] = {}
    for cut in contrasts.design(rows):
        if not cut.clause or any(f.kind != "memory" for f in cut.clause):
            continue
        left, right = rows[cut.left], rows[cut.right]
        y = cut.target
        x, z = left["targets"][y], right["targets"][y]
        clock = left["time"]
        clause = frozenset(Fact(f.source, y, "delayed_path") for f in cut.clause)
        for i, j in _intervals(cut.indices):
            # Select extrema with exact binary input arithmetic near strict ties.
            delta = np.subtract(x[i : j + 1], z[i : j + 1], dtype=float)
            if delta.min() >= 0 or delta.max() <= 0:
                continue
            lower, lo = _extreme(x, z, i, delta, min)
            upper, hi = _extreme(x, z, i, delta, max)
            gap = min(-lower, upper)
            if gap <= 2 * Fraction(float(errors[y])) or (
                clause in best and gap <= best[clause][0]
            ):
                continue
            best[clause] = (
                gap,
                Crossing(
                    clause,
                    (left["trajectory_id"], right["trajectory_id"]),
                    y,
                    (float(clock[i]), float(clock[j])),
                    (float(clock[lo]), float(clock[hi])),
                    (float(lower), float(upper)),
                ),
            )
    return tuple(best[c][1] for c in sorted(best, key=contrasts.key))


def simultaneous_errors(
    rows: list[dict], sigma: dict[str, float], alpha: float
) -> dict:
    """One band for all components, pairs and times. Starts are exact.

    Assumes centered Gaussian marginal errors with known per-output SD.
    Arbitrary dependence among the measurement errors is allowed.
    """
    contrasts.check_scale(rows, sigma, positive=True)
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    n = sum(len(r["time"]) - 1 for r in rows) * len(sigma)
    z = norm.isf(alpha / (2 * n))
    return {k: float(z * s) for k, s in sigma.items()}
