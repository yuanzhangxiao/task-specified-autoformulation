"""Dose-balanced meal features and training-only guards for the T2 pilot."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import recovery_peak_timing as peaks
from autoformalism.research.feature_refit import FeatureSearch, _square
from autoformalism.research.peak_recovery_probe import OFFSETS
from autoformalism.research.revision_feasibility import removals
from autoformalism.research.revision_rate_coordinates import identify

POLICY = {
    "phase_mse_factor": 1.10,
    "total_nmse_factor": 1.01,
    "height_floor_fraction": 0.02,
    "timing_slack_samples": 1,
    "lag_minutes": 10,
    "max_timing_minutes": peaks.TOLERANCE_MIN,
    "min_shape_gain": 0.05,
}
# Each block gets equal mass inside each dose. Levels and 10-minute changes
# share the original insulin scale. Shifted copies divide their dose's mass.
BLOCKS = ("rise", "fall", "peak_level", "shoulders", "changes")


@dataclass(frozen=True)
class Meal:
    key: str
    group: str
    section: slice
    time: np.ndarray
    measured: np.ndarray
    original: np.ndarray
    center: int
    lag: int
    neighbors: np.ndarray
    allowed: float

    @classmethod
    def build(cls, curve: dict, event: dict, offset: int) -> Meal:
        """Index absolute sample times first, then crop to the post-onset window."""
        time = np.asarray(curve["time"], float)
        start = int(np.searchsorted(time, event["meal_onset_min"]))
        if (
            start >= len(time)
            or time[start] != event["meal_onset_min"]
            or len(time) - start < 3
            or not np.allclose(np.diff(time), 1.0, rtol=0, atol=1e-9)
        ):
            raise ValueError("Expected a one-minute grid with a sampled meal onset")
        section = slice(offset + start, offset + len(time))
        t = time[start:]
        y = np.asarray(curve["observed"]["I"], float)[start:]
        pred = np.asarray(curve["predicted"]["I"], float)[start:]
        j = int(np.argmax(y))
        neighbors = j + np.asarray(OFFSETS)
        if (
            t[j] != event["observed_time"]
            or min(neighbors) < 0
            or max(neighbors) >= len(y)
            or peaks._time(t, y)[0] is None
            or peaks._time(t, pred)[0] is None
        ):
            raise ValueError("Unresolved original peak or incomplete window")
        allowed = min(
            POLICY["max_timing_minutes"],
            abs(t[int(np.argmax(pred))] - t[j]) + POLICY["timing_slack_samples"],
        )
        return cls(
            curve["trajectory_id"],
            event["group_id"],
            section,
            t,
            y,
            pred,
            j,
            POLICY["lag_minutes"],
            neighbors,
            float(allowed),
        )

    def blocks(self, error: np.ndarray) -> dict:
        """Observed phases are fixed, even when a fitted peak moves."""
        j = self.center
        return {
            "rise": error[1:j],
            "fall": error[j + 1 :],
            "peak_level": error[j : j + 1],
            "shoulders": error[self.neighbors] - error[j],
            "changes": error[self.lag :] - error[: -self.lag],
        }

    def height_budget(self) -> float:
        """Protect actual maxima, with a floor for near-perfect originals."""
        return max(
            abs(float(max(self.original) - max(self.measured))),
            POLICY["height_floor_fraction"] * float(np.ptp(self.measured)),
        )

    def guards(self, error: np.ndarray, sd: float, timed: bool) -> list[np.ndarray]:
        """Return slacks and their directional derivatives on the active samples."""
        old = (self.original - self.measured) / sd
        result = []
        for seg in (
            slice(1, self.center),
            slice(self.center + 1, None),
            slice(1, None),
        ):
            bound = (POLICY["phase_mse_factor"] - 0.001) * np.mean(
                old[seg] ** 2
            ) + 1e-12
            slack = -_square(error[seg]) / bound
            slack[0] += 1
            result.append(slack)
        pred = error.copy()
        pred[:, 0] += self.measured / sd
        peak = pred[np.argmax(pred[:, 0])].copy()
        peak[0] -= self.measured[self.center] / sd
        for sign in (-1, 1):
            slack = sign * peak
            slack[0] += self.height_budget() / sd + 1e-7
            result.append(slack)
        if timed:
            # Require a higher sample inside the permitted time band. Exact
            # uniqueness, prominence and timing are independently replayed.
            mask = abs(self.time - self.time[self.center]) <= self.allowed
            inside, outside = pred[mask], pred[~mask]
            margin = inside[inside[:, 0].argmax()] - outside[outside[:, 0].argmax()]
            margin[0] -= 1e-6
            result.append(margin)
        return result


def windows(rows: list, curves: list) -> list[Meal]:
    """Derive eligibility once from the replayed original training model."""
    events = peaks.timing(rows, curves)["events"]
    if [r["trajectory_id"] for r in rows] != [r["trajectory_id"] for r in curves]:
        raise ValueError("Changed training order")
    cursor = 0
    meals = []
    for c in curves:
        e = events[c["trajectory_id"]]
        if e["group_id"] is not None:
            meals.append(Meal.build(c, e, cursor))
        cursor += len(c["time"])
    if not meals:
        raise ValueError("No eligible meals")
    return meals


def residual(meals: list[Meal], errors: np.ndarray) -> np.ndarray:
    """The mean square equals the mean of dose, event and block means."""
    counts = Counter(m.group for m in meals)
    pieces = []
    for m in meals:
        for block in m.blocks(errors[m.section]).values():
            pieces.append(block / np.sqrt(len(block) * counts[m.group]))
    joined = np.concatenate(pieces)
    return joined * np.sqrt(len(joined) / (len(counts) * len(BLOCKS)))


class JointSearch(FeatureSearch):
    """Fit the whole graph under the previous guards and feature-specific limits."""

    def __init__(self, obj, original: dict, *, timed: bool):
        e = obj.engine
        self.channel = e.names.index("I")
        self.timed = timed
        checked = e.replay({"parameters": original})
        if checked is None:
            raise ValueError("Unresolved baseline")
        curves = checked[1]["curves"]
        self.meals = windows(e.train, curves)
        baseline = {r["trajectory_id"]: checks.error([r], e.scales)[0] for r in curves}
        self.total_bound = (POLICY["total_nmse_factor"] - 0.001) * np.mean(
            list(baseline.values())
        ) + 1e-12
        upper = obj.high.copy()
        rate = identify(obj)
        upper[rate.index] = np.log(rate.maximum * rate.scale)
        super().__init__(
            e,
            original,
            baseline,
            lambda a: residual(self.meals, a[self.channel]),
            obj.low,
            upper,
            extra=removals(obj),
            contrasts=[(obj.channel, a, b, j) for a, b, j, *_ in obj.pairs],
        )

    def evaluate(self, z, derivatives=False):
        errors, features, matrix = super().evaluate(z, derivatives)
        # Same post-initial, equal-event definition as the replay.
        overall = (
            -np.mean(
                [_square(errors[:, s][:, 1:]) for s in self.slices[: len(self.e.rows)]],
                axis=0,
            )
            / self.total_bound
        )
        overall[0] += 1
        extra = [overall]
        for m in self.meals:
            extra.extend(
                m.guards(
                    errors[self.channel, m.section],
                    self.e.scale[self.channel],
                    self.timed,
                )
            )
        constraints = np.vstack([matrix, *extra])
        if not np.isfinite(constraints).all():
            raise ArithmeticError("Non-finite feature constraint")
        return errors, features, constraints
