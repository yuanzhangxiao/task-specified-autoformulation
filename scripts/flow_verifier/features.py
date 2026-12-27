"""Simultaneous outer bounds on features of a sampled departure.

The uncertainty set is a uniform box around the supplied signed departures.
No smoothness, event independence or interpolation at missing samples is assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .language import MODES

Feature = Literal["peak", "time", "recovery"]
FEATURES = ("peak", "time", "recovery")


def number(v: object) -> bool:
    return type(v) in {int, float} and math.isfinite(v)


@dataclass(frozen=True)
class Bound:
    """An explicit closed interval supplied by a user or a formal contract."""

    feature: Feature
    lower: float
    upper: float
    role: str = "required"

    def __post_init__(self):
        if (
            self.feature not in FEATURES
            or not number(self.lower)
            or not number(self.upper)
            or self.lower > self.upper
            or (self.feature != "time" and self.lower < 0)
            or (self.feature == "recovery" and self.upper > 1)
            or not isinstance(self.role, str)
            or self.role not in MODES
        ):
            raise ValueError("Invalid feature bound")


@dataclass(frozen=True)
class Sample:
    """The set of possible peak times can be disconnected."""

    peak: tuple[float, float]
    times: tuple[float, ...]
    recovery: tuple[float, float] | None

    def test(self, bound: Bound) -> dict:
        if bound.feature == "time":
            possible = self.times
            hits = [bound.lower <= t <= bound.upper for t in possible]
            inside, outside = bool(hits) and all(hits), bool(hits) and not any(hits)
        else:
            possible = self.peak if bound.feature == "peak" else self.recovery
            inside = outside = False
            if possible:
                lo, hi = possible
                inside = bound.lower <= lo and hi <= bound.upper
                outside = hi < bound.lower or lo > bound.upper
        if bound.role == "forbidden":
            inside, outside = outside, inside
        return {
            "kind": bound.feature,
            "role": bound.role,
            "interval": [bound.lower, bound.upper],
            "possible": list(possible) if possible else None,
            "status": "consistent"
            if inside
            else "conflict"
            if outside
            else "unresolved",
            "binding": bound.role != "optional",
        }


def bounds(time, departure, radius: float) -> Sample:
    """Project a simultaneous box to peak, times and fraction recovered.

    The last sample cannot simultaneously be maximal and minimal. Optimize its
    contribution to the ratio separately from the largest preceding magnitude.
    """
    if not number(radius) or radius < 0:
        raise ValueError("Invalid simultaneous radius")
    t = np.asarray(time, dtype=float)
    x = np.asarray(departure, dtype=float)
    if (
        t.shape != x.shape
        or x.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
        or not np.all(t[1:] > t[:-1])
    ):
        raise ValueError("Invalid response samples")
    mag = abs(x)
    lo = np.maximum(0.0, mag - radius)
    hi = mag + radius
    if not np.isfinite(hi).all():
        raise ValueError("Unbounded response")
    peak = float(lo.max()), float(hi.max())
    if peak[0] == 0:
        # Even the existence of an excursion is uncertain.
        return Sample(peak, (), None)
    times = tuple(t[hi >= peak[0]].tolist())
    lower = 1.0 - hi[-1] / max(lo[:-1].max(), hi[-1])
    upper = 1.0 - lo[-1] / max(hi[:-1].max(), lo[-1])
    return Sample(peak, times, (float(lower), float(upper)))


def assess(time, observed, predicted, radius: float, bound: Bound) -> dict:
    """Separate a fitted realization from evidence about the requested interval."""
    data = bounds(time, observed, radius).test(bound)
    fit = bounds(time, predicted, 0.0).test(bound)
    return {
        "observations": data,
        "model": fit,
        "status": fit["status"],
        "data_challenge": data["status"] == "conflict",
        "binding": fit["binding"],
    }


def separation(x: tuple[float, ...], y: tuple[float, ...]) -> float | None:
    """Minimum separation of peaks in two ordered sets, in linear time."""
    if not x or not y:
        return None
    i = j = 0
    gap = math.inf
    while i < len(x) and j < len(y):
        gap = min(gap, abs(x[i] - y[j]))
        if x[i] < y[j]:
            i += 1
        else:
            j += 1
    return gap


def point_errors(time, observed, predicted, radius: float) -> dict:
    """Compare predictions with the joint measurement envelope, without a cutoff."""
    sample = bounds(time, observed, radius)
    p = bounds(time, predicted, 0.0)
    observed_peak = float(np.max(np.abs(observed)))
    peak = p.peak[0]
    return {
        "peak_error": abs(peak - observed_peak),
        "time_error": separation(p.times, bounds(time, observed, 0.0).times),
        "recovery_error": abs(
            p.recovery[0] - (1.0 - abs(float(observed[-1])) / observed_peak)
        )
        if observed_peak > 0 and p.recovery
        else None,
        "within_peak": sample.peak[0] <= peak <= sample.peak[1],
        "within_time": not set(p.times).isdisjoint(sample.times)
        if p.times and sample.times
        else None,
        "within_recovery": sample.recovery[0] <= p.recovery[0] <= sample.recovery[1]
        if sample.recovery and p.recovery
        else None,
    }
