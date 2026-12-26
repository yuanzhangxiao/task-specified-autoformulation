"""Training-only fitting helpers for a small family of executable causal ODEs.

Use a common dimensionless clock. Each input is interpolated linearly.
Only initial readings and the designated fitting responses enter a Fold.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter

from autoformalism.research.formal_task import Task

RATES = (2.0, 8.0, 32.0)
Signals = dict[str, np.ndarray]
Projection = Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]


def response(t: np.ndarray, x: np.ndarray, a: float) -> np.ndarray:
    """Zero-start J_a(x) driven by exact linear input interpolation."""
    h = np.diff(t)
    if x.ndim != 2 or x.shape[1] != len(t) or len(t) < 2 or np.any(h <= 0) or a < 0:
        raise ValueError("Invalid filter design")
    if a == 0:
        z = np.cumsum(h * (x[:, :-1] + x[:, 1:]) * 0.5, axis=1)
    else:
        dt, index = np.unique(h, return_inverse=True)
        # Exact flow of [state, driver, driver slope] across one interval.
        sys = np.array([[-a, 1.0, 0], [0, 0, 1.0], [0, 0, 0]])
        terms = np.array([expm(sys * s)[0] for s in dt])[index]
        inc = terms[:, 1] * x[:, :-1] + terms[:, 2] * np.diff(x, axis=1) / h
        if len(dt) == 1:
            z = lfilter([1], [1, -terms[0, 0]], inc, axis=1)
        else:
            z = inc
            for i in range(1, len(h)):
                z[:, i] += terms[i, 0] * z[:, i - 1]
    return np.column_stack((np.zeros(len(x)), z))


def cascade(left: np.ndarray, right: np.ndarray, a: float, b: float) -> np.ndarray:
    """J_a J_b = (J_a - J_b)/(b - a) for a!=b and zero starts."""
    if a == b:
        raise ValueError("Need distinct rates")
    return (left - right) / (b - a)


@dataclass
class Fold:
    """The event rows after time zero for omitted targets are unavailable here."""

    task: Task
    events: tuple[str, ...]
    fit: np.ndarray
    time: np.ndarray
    duration: float
    observed: Signals
    starts: Signals
    signals: Signals
    centers: dict[str, float]
    scales: dict[str, float]
    _memo: dict[tuple, np.ndarray] = field(default_factory=dict, repr=False)
    extra: frozenset[tuple[str, str, str]] = frozenset()
    _filtered: dict[str, tuple[str, float]] = field(default_factory=dict, repr=False)
    project: Projection | None = field(default=None, repr=False)

    @property
    def shape(self):
        return len(self.events), len(self.time)

    def x(self, s: str) -> np.ndarray:
        if s == "@constant":
            return np.ones(self.shape)
        return self.signals[s] - self.centers[s]

    def additional(
        self,
        assignment: str,
        drivers: tuple[str, ...],
        target: str,
        a: float,
        b: float,
    ) -> tuple[str, ...]:
        """Offer a delayed copy only at explicitly nominated, active ports."""
        if not self.extra:
            return ()
        unused = set(RATES) - {a, b}
        if len(unused) != 1:
            raise ValueError("Expected two distinct grid rates")
        c = unused.pop()
        names = []
        for s in drivers:
            if (assignment, s, target) in self.extra:
                if s not in self.signals:
                    raise ValueError("Only supplied signals can gain this filter")
                name = f"@history/{s}/{target}/{c}"
                if name in self.signals:
                    raise ValueError("Filter name collision")
                self._filtered[name] = (s, c)
                names.append(name)
        return tuple(names)

    def lag(self, s: str, a: float) -> np.ndarray:
        if (s, a) not in self._memo:
            if s in self._filtered:
                # J_a(c J_c x) via partial fractions. Do not re-interpolate Z.
                source, c = self._filtered[s]
                self._memo[s, a] = c * self.twice(source, a, c)
            else:
                self._memo[s, a] = response(self.time, self.x(s), a)
        return self._memo[s, a]

    def twice(self, s: str, a: float, b: float) -> np.ndarray:
        if (s, a, b) not in self._memo:
            self._memo[s, a, b] = cascade(self.lag(s, a), self.lag(s, b), a, b)
        return self._memo[s, a, b]

    def scale(self, s: str) -> float:
        if (s, "sd") not in self._memo:
            x = self.signals[s][self.fit]
            self._memo[s, "sd"] = np.array(x.std() if np.ptp(x) else 1.0)
        return float(self._memo[s, "sd"])


def split(task: Task, rows: list[dict], parity: int) -> Fold:
    """Split whole events by supplied order. Access only allowed fold targets."""
    if parity not in (0, 1) or len(rows) < 2:
        raise ValueError("Need two event halves")
    ids = tuple(r["trajectory_id"] for r in rows)
    if len(set(ids)) != len(ids) or any(not s.startswith("train_") for s in ids):
        raise ValueError("Unique public training events required")
    t = np.asarray(rows[0]["time"], float)
    if (
        len(t) < 3
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or any(not np.array_equal(r["time"], t) for r in rows)
    ):
        raise ValueError("Require a common increasing event clock")
    duration = float(t[-1] - t[0])
    mask = np.arange(len(rows)) % 2 == parity
    targets = task.names("targets")
    starts = {
        s: np.array([r["targets"][s][0] for r in rows], float)[:, None] for s in targets
    }
    observed = {
        s: np.array([r["targets"][s][1:] for k, r in enumerate(rows) if mask[k]], float)
        for s in targets
    }
    signals = {}
    for key, role in (
        ("inputs", "external_inputs"),
        ("auxiliaries", "auxiliaries"),
        ("covariates", "fixed_covariates"),
    ):
        for s in task.names(role):
            x = np.asarray([r[key][s] for r in rows], float)
            if key == "covariates":
                x = np.repeat(x[:, None], len(t), axis=1)
            if x.shape != (len(rows), len(t)):
                raise ValueError("Bad supplied channel")
            signals[s] = x
    if not all(
        np.isfinite(x).all()
        for x in (*signals.values(), *starts.values(), *observed.values())
    ):
        raise ValueError("Non-finite public values")
    scales = {
        s: float(y.std()) if np.ptp(y) else max(1.0, float(abs(y).max()))
        for s, y in observed.items()
    }
    return Fold(
        task,
        ids,
        mask,
        (t - t[0]) / duration,
        duration,
        observed,
        starts,
        signals,
        {
            k: float(x[mask].mean()) if np.ptp(x[mask]) else float(x[mask][0, 0])
            for k, x in signals.items()
        },
        scales,
    )


@dataclass
class Prediction:
    """One executable law and the named coefficients actually fitted."""

    values: Signals
    coefficients: dict[str, float]
    rank: int
    rates: tuple[float, ...]

    def check(self, fold: Fold) -> None:
        if set(self.values) != set(fold.starts) or any(
            x.shape != fold.shape
            or not np.isfinite(x).all()
            or not np.allclose(x[:, :1], fold.starts[k], atol=1.0e-9, rtol=1.0e-10)
            for k, x in self.values.items()
        ):
            raise ArithmeticError("Invalid forecast or changed starts")

    def warnings(self, fold: Fold, mask: np.ndarray) -> dict[str, float]:
        """Report physical domain violations, leaving trial laws untouched."""
        bounds = fold.task.domains
        return {
            s: float(x[mask].min())
            for s, x in self.values.items()
            if (bounds[s] == "positive" and x[mask].min() <= 0)
            or (bounds[s] == "nonnegative" and x[mask].min() < 0)
        }

    def fit_score(self, f: Fold) -> float:
        return float(
            np.mean(
                [
                    np.mean(((self.values[s][f.fit, 1:] - v) / f.scales[s]) ** 2)
                    for s, v in f.observed.items()
                ]
            )
        )


def linear(
    f: Fold, base: Signals, terms: Mapping[str, Signals], rates: tuple[float, ...]
) -> Prediction:
    """Joint scaled least squares with one coefficient shared by all its uses."""
    nfit = int(f.fit.sum()) * (len(f.time) - 1)

    def col(effect, s):
        if s not in effect:
            return np.zeros(nfit)
        return effect[s][f.fit, 1:].ravel() / f.scales[s]

    if any(not v or not v.keys() <= base.keys() for v in terms.values()):
        raise ValueError("Term has an unknown destination")
    if not terms:
        return Prediction(base.copy(), {}, 0, rates)
    x = np.column_stack(
        [np.concatenate([col(v, s) for s in base]) for v in terms.values()]
    )
    y = np.concatenate(
        [f.observed[s].ravel() / f.scales[s] - col(base, s) for s in base]
    )
    scale = np.linalg.norm(x, axis=0)
    scale[scale == 0] = 1
    gain, _, rank, _ = np.linalg.lstsq(x / scale, y, rcond=1e-10)
    if f.project is not None:
        # Only fitting responses enter this correction. Exact starts are fixed.
        limits = []
        for s in base:
            domain = f.task.domains[s]
            if domain == "unspecified":
                limits.append(np.full(nfit, -np.inf))
            else:
                floor = 1e-9 if domain == "positive" else 0.0
                limits.append(floor - col(base, s))
        gain = f.project(x / scale, gain, np.concatenate(limits), int(rank))
    coeffs = dict(zip(terms, map(float, gain / scale), strict=True))
    values = {s: v.copy() for s, v in base.items()}
    for name, effects in terms.items():
        for s, signal in effects.items():
            values[s] += coeffs[name] * signal
    return Prediction(values, coeffs, int(rank), rates)


def combine(left: Prediction, right: Prediction) -> Prediction:
    if (
        left.values.keys() & right.values.keys()
        or left.coefficients.keys() & right.coefficients.keys()
    ):
        raise ValueError("Duplicate equation or coefficient")
    return Prediction(
        left.values | right.values,
        left.coefficients | right.coefficients,
        left.rank + right.rank,
        left.rates + right.rates,
    )
