"""Robust posterior envelopes when the prior response strength is uncertain."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, softmax

from . import bank, storage

SETTING = "b8638b95621d98aa635db96e022f8b4729b42c76d1e8d650fd86eeca233d4af0"
MASKS = np.arange(1, 8)
INSIDE = (MASKS[:, None] & (1 << np.arange(3))) != 0
SIZES = INSIDE.sum(axis=1)


def settings():
    return storage.read(
        storage.FILE.with_name("phase_c_ordered_scale_v1.json"), SETTING
    )


@dataclass(frozen=True)
class Spectrum:
    """Eigenvalues of the added signal covariance after baseline whitening."""

    values: np.ndarray
    coordinates: np.ndarray

    @classmethod
    def make(cls, chol: np.ndarray, added: np.ndarray):
        x = solve_triangular(chol, added, lower=True)
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        return cls(s * s, solve_triangular(chol.T, u, lower=False))

    def evidence(self, squares, log_variance):
        """Log marginal likelihood relative to the no-response model."""
        v = np.exp(np.atleast_1d(log_variance))[:, None] * self.values
        return 0.5 * (squares @ (v / (1 + v)).T - np.log1p(v).sum(axis=1))

    def range(self, squares, low, high, tolerance, limit):
        """Enclose extrema using a uniform second-derivative bound per observation."""
        if low >= high or tolerance <= 0 or limit < 1 or np.min(squares) < 0:
            raise ValueError("Invalid log-variance domain")
        curvature = (len(self.values) + squares.sum(axis=1)) / 8.0
        n = max(
            1, ceil((high - low) * sqrt(float(np.max(curvature)) / (8 * tolerance)))
        )
        if n > limit:
            raise ValueError("Resolution budget cannot certify the requested tolerance")
        grid = self.evidence(squares, np.linspace(low, high, n + 1))
        radius = curvature * (high - low) ** 2 / (8 * n * n)
        return grid.min(axis=1), grid.max(axis=1), radius, n


def lower_masses(low, high):
    """Minimum probability of each nonempty class subset over a likelihood box."""
    if (
        low.shape != high.shape
        or low.ndim != 2
        or low.shape[1] != 3
        or np.any(low > high)
    ):
        raise ValueError("Invalid likelihood box")
    log_w = np.where(INSIDE, low[:, None, :], high[:, None, :])
    if not np.isfinite(log_w).all():
        raise ValueError("Nonfinite likelihood")
    return np.where(INSIDE, softmax(log_w, axis=-1), 0).sum(axis=-1)


def choose(lower, level):
    """Smallest adequately supported set. Equal sizes favor larger lower mass."""
    if (
        lower.ndim != 2
        or lower.shape[1] != 7
        or not 0 < level < 1
        or not np.isfinite(lower).all()
    ):
        raise ValueError("Invalid mass or decision threshold")
    hit = lower >= level
    if not np.all(hit[:, -1]):
        raise ValueError("Insufficient total mass")
    ranking = np.where(hit, lower - 2 * SIZES, -np.inf)
    return MASKS[np.argmax(ranking, axis=-1)]


@dataclass(frozen=True)
class Robust:
    classes: tuple[Spectrum, Spectrum]

    @classmethod
    def prepare(cls, d: bank.Design):
        if d.rho != 0:
            raise ValueError("Whiten the complete observation law first")
        base, *active = bank.equations(d, "broad")
        chol = np.linalg.cholesky(np.eye(len(base)) + base @ base.T)
        return cls(tuple(Spectrum.make(chol, x[:, base.shape[1] :]) for x in active))

    def infer(self, y: np.ndarray, cfg: dict):
        """Use only observed responses and the design. No generating scale is used."""
        lo, hi = 2 * log(cfg["min_sd"]), 2 * log(cfg["max_sd"])
        zeros = np.zeros(len(y))
        low = [zeros]
        high = [zeros]
        tol = [zeros]
        unit = [zeros]
        mixture = [zeros]
        mesh = []
        for model in self.classes:
            squares = (y @ model.coordinates) ** 2
            a, b, e, n = model.range(
                squares, lo, hi, cfg["grid_tolerance_log"], cfg["max_intervals"]
            )
            low.append(a)
            high.append(b)
            tol.append(e)
            mesh.append(n)
            unit.append(model.evidence(squares, 0.0)[:, 0])
            log_grid = model.evidence(
                squares, np.linspace(lo, hi, cfg["mixture_points"])
            )
            mixture.append(logsumexp(log_grid, axis=1) - log(log_grid.shape[1]))
        a, b, error = map(np.column_stack, (low, high, tol))
        inner = lower_masses(a, b)
        lower = lower_masses(a - error, b + error)
        upper = np.column_stack(
            [1 - lower[:, 6 - t] for t in range(1, 7)] + [np.ones(len(y))]
        )
        keep = choose(lower, cfg["coverage"])
        possible = choose(inner, cfg["coverage"])
        return {
            "robust": keep,
            "unit": softmax(np.column_stack(unit), axis=1),
            "mixture": softmax(np.column_stack(mixture), axis=1),
            "lower": lower,
            "upper": upper,
            "numerical_gap": (inner - lower).max(axis=1),
            "minimal": SIZES[keep - 1] == SIZES[possible - 1],
            "intervals": max(mesh),
        }

    def oracle(self, y, strength):
        logits = [np.zeros(len(y))]
        for law in self.classes:
            logits.append(
                law.evidence((y @ law.coordinates) ** 2, 2 * log(strength))[:, 0]
            )
        return softmax(np.column_stack(logits), axis=1)


def point_set(p: np.ndarray, level: float):
    return choose(p @ INSIDE.T, level)
