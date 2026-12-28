"""What sparse independent measurements can say about a complete grid."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi

from .geometry import Panel, Policy, norm


def necessary_sites(n: int, alpha: float, power: float, changed: int = 1) -> int:
    """Lower bound if every subset of this size can hide a violation.

    Condition on a positive decision and count the subsets it missed. Works
    even for adaptive sampling with a hard cap on DISTINCT positions.
    """
    if not (
        type(n) is int
        and type(changed) is int
        and 1 <= changed <= n
        and 0 < alpha < power < 1
    ):
        raise ValueError("Invalid site count or error budget")
    denominator = math.comb(n, changed)
    lo, hi = -1, n
    while hi - lo > 1:
        m = (lo + hi) // 2
        if math.comb(n - m, changed) / denominator * power > alpha:
            lo = m
        else:
            hi = m
    return hi


def _check_clock(t: np.ndarray) -> None:
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Need finite strictly increasing clocks")


def curvature(times: list[np.ndarray], residual: np.ndarray) -> float:
    """Retrospective audit only. A prospective bound must be supplied separately."""
    if (
        residual.shape != (sum(map(len, times)),)
        or not np.isfinite(residual).all()
        or not times
    ):
        raise ValueError("Expected one complete residual per position")
    largest = 0.0
    offset = 0
    for t in times:
        _check_clock(t)
        r = residual[offset : offset + len(t)]
        slopes = np.diff(r) / np.diff(t)
        if len(slopes) > 1:
            second = 2 * np.diff(slopes) / (t[2:] - t[:-2])
            largest = max(largest, float(abs(second).max()))
        offset += len(t)
    return largest


@dataclass(frozen=True)
class Grid:
    """A shared time partition, with interpolation only within each event."""

    measured: np.ndarray
    left: np.ndarray
    weight: np.ndarray
    coefficient: float
    inflation: float

    def extend(self, reference: np.ndarray, readings: np.ndarray) -> np.ndarray:
        """Interpolate the deviation from a prediction fixed before measurement."""
        if (
            reference.shape != self.left.shape
            or readings.shape != self.measured.shape
            or not np.isfinite(reference).all()
            or not np.isfinite(readings).all()
        ):
            raise ValueError("Observation and prediction lengths differ")
        error = readings - reference[self.measured]
        return (
            reference
            + (1 - self.weight) * error[self.left]
            + self.weight * error[self.left + 1]
        )

    def radius(self, cap: float, sd: float, alpha: float) -> float:
        """RMS radius with failure probability at most alpha, Gaussian errors."""
        if not (0 <= cap < math.inf and 0 <= sd < math.inf and 0 < alpha < 1):
            raise ValueError("Invalid measurement or smoothness assumption")
        return cap * self.coefficient + self.inflation * sd * float(
            chi.isf(alpha, len(self.measured))
        )

    def assess(
        self,
        panel: Panel,
        reference: np.ndarray,
        readings: np.ndarray,
        rule: Policy,
        *,
        cap: float,
        sd: float,
    ) -> dict:
        values = self.extend(reference, readings)
        d = panel.distances(values)
        gap = float(panel.margins(d, rule)[0])
        r = self.radius(cap, sd, rule.alpha)
        verdict = "unresolved"
        if panel.blockage:
            verdict = panel.blockage
        elif gap > r:
            verdict = "inside"
        elif d[0, 0] - r >= rule.high:
            verdict = "outside_target"
        elif d[0, 1:].min() + r <= rule.low:
            verdict = "rival_within_tolerance"
        return {
            "status": verdict,
            "radius": r,
            "interpolated_gap": gap,
            "interpolated_distances": d[0].tolist(),
            "maximum_cap_for_support": None
            if not self.coefficient
            else (gap - self.radius(0, sd, rule.alpha)) / self.coefficient,
        }


def grid(times: list[np.ndarray], intervals: int) -> Grid:
    """Include endpoints. Never bridge across event boundaries."""
    if not times or type(intervals) is not int or intervals < 1:
        raise ValueError("Need events and a positive number of intervals")
    measured = []
    locations = []
    weights = []
    coefficients = []
    offset = 0
    for t in times:
        _check_clock(t)
        knots = np.unique(
            [
                int(np.argmin(abs(t - a)))
                for a in np.linspace(t[0], t[-1], intervals + 1)
            ]
        )
        sample = t[knots]
        left = np.clip(np.searchsorted(sample, t, side="right") - 1, 0, len(knots) - 2)
        u, v = sample[left], sample[left + 1]
        locations.append(left + len(measured))
        weights.append((t - u) / (v - u))
        coefficients.append((t - u) * (v - t) / 2)
        measured.extend(offset + knots)
        offset += len(t)
    ix = np.concatenate(locations)
    w = np.concatenate(weights)
    columns = np.bincount(ix, 1 - w, minlength=len(measured)) + np.bincount(ix + 1, w)
    return Grid(
        np.asarray(measured),
        ix,
        w,
        float(norm(np.concatenate(coefficients)) / math.sqrt(len(w))),
        float(math.sqrt(columns.max() / len(w))),
    )
