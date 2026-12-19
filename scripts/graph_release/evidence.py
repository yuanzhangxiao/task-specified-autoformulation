"""Anytime, simultaneous graph exclusion and one coherent model posterior.

The likelihood of the held-out training events enters the posterior once.
Pair differences are a separate diagnostic. Overlap does not require
independence between contrasts. No posterior threshold is a frequentist test.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, sqrt

import numpy as np
from scipy.special import logsumexp, ndtr

from autoformalism.research.integrated_forecast import inputs
from autoformalism.research.trajectory_function_fitting import _rows

from .contrasts import check_scale, design, key
from .topology import Clause, Fact


@dataclass(frozen=True)
class Forecast:
    """A fixed, complete set of predictions from disjoint training events."""

    name: str
    fitting_ids: frozenset[str]
    support: frozenset[Fact]
    predicted: tuple[dict, ...]
    weight: float = 1.0

    @classmethod
    def issue(cls, name, fitting_ids, support, predict, rows, weight=1.0):
        """Expose just the inputs, grid and known initial conditions to predict."""
        return cls(
            name,
            frozenset(fitting_ids),
            frozenset(support),
            tuple(predict([inputs(e) for e in rows])),
            weight,
        )


def _weights(rows: list[dict], bank: tuple[Forecast, ...]) -> np.ndarray:
    ids = {r["trajectory_id"] for r in rows}
    if len({entry.name for entry in bank}) != len(bank):
        raise ValueError("Repeated hypothesis id")
    for entry in bank:
        if entry.fitting_ids & ids:
            raise ValueError("Fitting events overlap assessment")
        if not isfinite(entry.weight) or entry.weight <= 0:
            raise ValueError("All prior weights must be positive and finite")
        for pred, event in zip(entry.predicted, rows, strict=True):
            if set(pred) != set(event["targets"]) or any(
                np.shape(v) != (len(event["time"]),) or not np.isfinite(v).all()
                for v in pred.values()
            ):
                raise ValueError("Incomplete or invalid prediction")
    w = np.log([f.weight for f in bank])
    return w - logsumexp(w)


def _delta(forecasts, y, left, right, selected, scale):
    return np.asarray(
        [
            (
                np.asarray(f.predicted[right][y], float)[selected]
                - np.asarray(f.predicted[left][y], float)[selected]
            )
            / scale
            for f in forecasts
        ]
    )


def log_components(
    d: np.ndarray,
    bias: float,
    forecasts: np.ndarray,
    log_prior: np.ndarray,
    *,
    robust: bool = True,
) -> np.ndarray:
    """Log evidence at each prefix, mixing over alternatives before testing.

    d is the standardized difference, possibly batched on leading axes.
    forecasts has shape (n_templates, time). The default splits mass equally
    between fixed predictions and a symmetric, model-free mixture if both
    are available. The latter mixes persistent signs and rapidly changing signs.
    """
    parts = []
    if len(forecasts):
        z = np.expand_dims(d, -2)
        inc = forecasts * z - 0.5 * forecasts**2 - bias * np.abs(forecasts)
        parts.append(logsumexp(np.cumsum(inc, axis=-1) + log_prior[:, None], axis=-2))
    if robust:
        diffuse = []
        for c in (0.25, 1.0, 4.0):
            penalty = 0.5 * c * c + bias * c
            hot = d * c
            # Stable log of the symmetric two-point mixture at each time.
            diffuse += [
                np.cumsum(hot - penalty, axis=-1),
                np.cumsum(-hot - penalty, axis=-1),
                np.cumsum(np.logaddexp(hot, -hot) - log(2) - penalty, axis=-1),
            ]
        parts.append(logsumexp(diffuse, axis=0) - log(len(diffuse)))
    if not parts:
        raise ValueError("No predictive alternatives")
    return logsumexp(parts, axis=0) - log(len(parts))


@dataclass(frozen=True)
class Screen:
    """Weights already include alpha. Each common prefix must sum to < 1."""

    clauses: tuple[Clause, ...]
    charge: np.ndarray  # distinct masks x synchronized prefixes
    contrasts: int
    alpha: float

    def __post_init__(self):
        if (
            self.charge.ndim != 2
            or len(self.charge) != len(self.clauses)
            or self.charge.shape[1] == 0
            or not np.isfinite(self.charge).all()
            or np.any(self.charge < 0)
            or not 0 < self.alpha < 1
        ):
            raise ValueError("Invalid graph screen")
        # Round contributions down onto a dyadic grid. All subset sums can
        # then be added exactly, independent of order. Capping at one cannot
        # change the mathematical crossing of a positive sum at one.
        unit = float(2 ** max(0, 53 - max(1, len(self.clauses)).bit_length()))
        q = np.floor(np.minimum(self.charge, 1.0) * unit) / unit
        q.setflags(write=False)
        object.__setattr__(self, "charge", q)

    def trajectory(self, support: frozenset[Fact]) -> np.ndarray:
        """Sum only across missed clauses at the same sample index."""
        missed = [i for i, c in enumerate(self.clauses) if not c & support]
        return self.charge[missed, :].sum(axis=0)

    def obstruction(self, support: frozenset[Fact]) -> Clause | None:
        """One necessary OR cut for every non-excluded extension of support."""
        missed = [i for i, c in enumerate(self.clauses) if not c & support]
        if not missed:
            return None
        sums = self.charge[missed, :].sum(axis=0)
        t = int(sums.argmax())
        if sums[t] < 1:
            return None
        # Use a prefix whose original-order sum still crosses. Recheck after
        # reduction to protect against roundoff in sum order.
        active = sorted(missed, key=lambda i: (-self.charge[i, t], i))
        end = int(np.searchsorted(np.cumsum(self.charge[active, t]), 1)) + 1
        take = sorted(active[:end])
        if self.charge[take, t].sum() < 1:
            take = missed
        return frozenset().union(*(self.clauses[i] for i in take))

    def individual(self) -> tuple[Clause, ...]:
        return tuple(
            c for c, w in zip(self.clauses, self.charge, strict=True) if w.max() >= 1
        )


def screen(
    rows: list[dict],
    sd: dict[str, float],
    *,
    alpha: float = 0.05,
    bank: tuple[Forecast, ...] = (),
    allowance: dict[str, float] | None = None,
    robust: bool = True,
) -> Screen:
    """Form all aligned contrasts. No time-zero outcomes enter the score.

    sd is known externally. The allowance is a deterministic per-reading bound
    on discrepancy around a compatible mean. No in-sample fitted noise scales.
    """
    cl = design(rows)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    check_scale(rows, sd, positive=True)
    if allowance is None:
        allowance = dict.fromkeys(sd, 0.0)
    check_scale(rows, allowance, positive=False)
    log_prior = _weights(rows, bank)
    n = max(len(row["time"]) for row in rows)
    unique = tuple(sorted({c.clause for c in cl}, key=key))
    slots = {c: i for i, c in enumerate(unique)}
    charge = np.zeros((len(unique), n))
    for c in cl:
        y = c.target
        scale = sqrt(2) * sd[y]
        bias = sqrt(2) * allowance[y] / sd[y]
        indices = np.asarray(c.indices)
        a, b = [
            np.asarray(rows[k]["targets"][y], float)[indices] for k in (c.left, c.right)
        ]
        f = _delta(bank, y, c.left, c.right, indices, scale)
        increments = log_components((b - a) / scale, bias, f, log_prior, robust=robust)
        if not np.isfinite(increments).all():
            raise ValueError("Nonfinite log evidence")
        lookup = np.searchsorted(indices, np.arange(n), side="right")
        trajectory = np.r_[0.0, increments][lookup] + log(alpha) - log(len(cl))
        # One weighted contribution >= 1 is already sufficient.
        charge[slots[c.clause]] += np.exp(np.minimum(0.0, trajectory))
    return Screen(unique, charge, len(cl), alpha)


def power_floor(signal, template, *, bias: float, alpha: float, weight: float) -> float:
    """Lower bound from one component of one missed contrast at fixed time."""
    d, f = np.asarray(signal, float), np.asarray(template, float)
    if (
        d.ndim != 1
        or f.shape != d.shape
        or not np.isfinite([d, f]).all()
        or not 0 < weight <= 1
        or not 0 < alpha < 1
        or not isfinite(bias)
        or bias < 0
    ):
        raise ValueError("Invalid power calculation")
    scale = np.linalg.norm(f)
    if not scale:
        return 0.0
    mean = d @ f - 0.5 * (f @ f) - bias * np.abs(f).sum()
    return float(ndtr((mean + log(weight) + log(alpha)) / scale))


def posterior(
    rows: list[dict], bank: tuple[Forecast, ...], sd: dict[str, float]
) -> np.ndarray:
    """Prefix posterior of fixed model/parameter points under independent noise.

    The first column is the prior given fitting data and exact initial readings.
    Unlike the screen this uses absolute predictions, each observation once.
    """
    _rows(rows, "train")
    check_scale(rows, sd, positive=True)
    if not bank:
        raise ValueError("Empty prior")
    initial = _weights(rows, bank)
    score = np.zeros((len(bank), max(len(e["time"]) for e in rows)))
    score[:, 0] = initial
    for i, e in enumerate(rows):
        for y in sorted(e["targets"]):
            p = np.array([entry.predicted[i][y][1:] for entry in bank], float)
            obs = np.asarray(e["targets"][y][1:], float)
            score[:, 1 : 1 + len(obs)] -= 0.5 * ((obs - p) / sd[y]) ** 2
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite log likelihood")
    joint = score.cumsum(axis=1)
    return np.exp(joint - logsumexp(joint, axis=0))
