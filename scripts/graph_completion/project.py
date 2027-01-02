"""Training-only integral matching. No measured trajectory is a predictor.

Use a piecewise-linear approximation of the measured states to propose sparse
rate supports and coefficient starts. Replace it by full autonomous rollout
for every fit, qualification, service, and internal prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, combinations_with_replacement
from math import sqrt

import numpy as np

from scripts.independent_verifier.training import Training

Factors = tuple[str, ...]
# Two-point Gaussian quadrature on a normalized interval.
NODES = np.array([(1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2])


@dataclass(frozen=True)
class Samples:
    t: Training

    @cached_property
    def sides(self):
        d = self.t.data
        names = (*self.t.brief.y, *self.t.brief.u)
        return dict(
            zip(
                names,
                np.stack(
                    (
                        np.vstack((d.prior, d.mesh.batch.left)),
                        np.vstack((d.reference, d.mesh.batch.right)),
                    ),
                    axis=1,
                ),
                strict=True,
            )
        )

    @cached_property
    def x(self):
        return {k: a + NODES[:, None] * (b - a) for k, (a, b) in self.sides.items()}

    @cached_property
    def weight(self):
        n = self.t.data.mesh.batch.sizes
        return np.repeat(1 / np.sqrt(len(n) * n), n)

    @cached_property
    def dt(self):
        return self.t.data.mesh.batch.delta

    @cached_property
    def rates(self):
        """Bracket the measured horizon down to a few observations."""
        duration = np.median(
            np.add.reduceat(self.dt, np.where(self.t.data.mesh.batch.reset)[0])
        )
        hi = min(2.0 / max(self.dt), 64.0 / duration, 80.0)
        lo = min(0.5 / duration, hi / 8)
        return tuple(float(v) for v in np.geomspace(lo, hi, 12))

    @cached_property
    def y(self):
        return {
            name: (self.sides[name][1] - self.sides[name][0]) * self.weight
            for name in self.t.brief.y
        }

    @cached_property
    def scale(self):
        return {
            k: max(float(y @ y), 1e-12 / self.t.data.mesh.weight[i] ** 2)
            for i, (k, y) in enumerate(self.y.items())
        }

    def history(self, driver: np.ndarray, rate: float, initial=0.0):
        """Exact leaky trace of a linear interpolant, reset at each event.

        Computes z'=r (x-z). Axis zero of driver holds the two endpoints.
        """
        if driver.shape != (2, len(self.dt)) or not 0 < rate < np.inf:
            raise ValueError("Expected endpoint pairs and a positive finite rate")
        a, b = driver
        h = rate * self.dt
        phi = -np.expm1(-h)
        inc = a * phi + (b - a) * (1 - phi / h)
        previous = np.empty_like(a, dtype=float)
        z = initial
        for i, reset in enumerate(self.t.data.mesh.batch.reset):
            if reset:
                z = initial
            previous[i] = z
            z = z * (1 - phi[i]) + inc[i]
        t = NODES[:, None]
        phi = -np.expm1(-t * h)
        return previous + phi * (a - previous) + (t - phi / h) * (b - a)

    @cached_property
    def memory(self):
        """Filter single axes once. Other linear directions are superpositions."""
        return {
            (k, r): self.history(v, r)
            for k, v in self.sides.items()
            for r in self.rates
        }

    def columns(self, hidden: dict[str, np.ndarray], terms: list[Factors]):
        values = self.x | hidden
        return np.column_stack(
            [self.weight * self.dt * monomial(values, k).mean(axis=0) for k in terms]
        )


def monomial(values: dict, k: Factors):
    if not 1 <= len(k) <= 3:
        raise ValueError("Unregistered product order")
    v = values[k[0]]
    for s in k[1:]:
        v = v * values[s]
    return v


def mixed(roles):
    """Axis and two-axis projection starts. Both orientations are optimized."""
    for a in roles:
        yield ((a, 1.0),)
    for a, b in combinations(roles, 2):
        for ratio in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
            c = sqrt(1.0 + ratio**2)
            yield ((a, 1.0 / c), (b, ratio / c))


def powers(names, degree):
    return list(combinations_with_replacement(sorted(names), degree))


@dataclass(frozen=True)
class Choice:
    error: float
    terms: tuple[Factors, ...]
    gains: tuple[float, ...]


class Fit:
    """Ordinary least squares with a small relative ridge in unit column norms."""

    def __init__(
        self, obs: Samples, target: str, h: dict[str, np.ndarray], terms: list[Factors]
    ):
        self.y = obs.y[target]
        self.denom = obs.scale[target]
        self.terms = tuple(terms)
        x = obs.columns(h, terms)
        self.size = np.maximum(np.linalg.norm(x, axis=0), 1e-14)
        self.x = x / self.size
        self.xy = self.x.T @ self.y
        self.gram = self.x.T @ self.x + 1e-8 * np.eye(len(terms))

    def solve(self, pick: list[int]) -> Choice:
        coef = np.linalg.solve(self.gram[np.ix_(pick, pick)], self.xy[pick])
        resid = self.y - self.x[:, pick] @ coef
        return Choice(
            float(resid @ resid / self.denom),
            tuple(self.terms[j] for j in pick),
            tuple(float(c) for c in coef / self.size[pick]),
        )

    def ladder(self, first: list[int], count: int, *, removals=0):
        """List best forward prefixes. A partial support need not be viable.

        First erase weak terms from a dense regression when requested. Then
        grow from the mandatory support, updating partial correlations.
        """
        if (
            len(set(first)) != len(first)
            or len(first) > count
            or any(not 0 <= i < len(self.terms) for i in first)
        ):
            raise ValueError("Invalid initial basis")
        if removals:
            keep = list(range(len(self.terms)))
            while len(keep) > max(len(first), count - removals):
                if len(keep) <= count:
                    yield self.solve(keep)
                inv = np.linalg.inv(self.gram[np.ix_(keep, keep)])
                score = (inv @ self.xy[keep]) ** 2 / np.diag(inv)
                options = [j for j, k in enumerate(keep) if k not in first]
                keep.pop(min(options, key=lambda j: score[j]))
            yield self.solve(keep)
            return
        chosen = first.copy()
        while True:
            choice = self.solve(chosen)
            yield choice
            if len(chosen) >= min(count, len(self.terms)):
                break
            s = self.gram[:, chosen]
            inv = np.linalg.solve(self.gram[np.ix_(chosen, chosen)], s.T)
            projected = self.xy - inv.T @ self.xy[chosen]
            squared = np.diag(self.gram) - np.sum(s * inv.T, axis=1)
            improvement = projected**2 / np.maximum(squared, 1e-8)
            improvement[chosen] = -1.0
            chosen.append(int(improvement.argmax()))
