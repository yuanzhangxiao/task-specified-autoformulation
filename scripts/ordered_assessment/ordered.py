"""Allocate two nested exclusions under a global and a per-row error budget."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, log

import numpy as np
from scipy.special import gammaincc

from scripts.graph_release.rank import Plan


@dataclass(frozen=True)
class Grid:
    size: int
    alpha: float = 0.025

    def __post_init__(self) -> None:
        if (
            type(self.size) is not int
            or not 2 <= self.size <= 2000
            or not 0 < self.alpha < 1
            or not 0 < self.capacity < self.size
            or not isclose(
                self.alpha, self.capacity / self.size, abs_tol=1e-15, rel_tol=0
            )
        ):
            raise ValueError("Choose an exact positive number of ranks")

    @property
    def capacity(self) -> int:
        return round(self.alpha * self.size)

    def guarantee(self) -> float:
        """Conservative joint reward fraction against the working alternative."""
        return (
            Plan(self.size, self.capacity).performance()["oracle_power_fraction_lower"]
            ** 2
        )


def _top(x: np.ndarray, k: int) -> np.ndarray:
    """A boundary tie costs a decision. Never accept more than k in a vector."""
    index = x.shape[-1] - k - 1
    boundary = np.partition(x, index, axis=-1)[..., index, None]
    return x > boundary + 1e-12 * (1 + np.abs(boundary))


def allocation(
    grid: Grid, current: np.ndarray, history: np.ndarray, *, memory: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Exact linear-time allocation on log densities, apart from ties.

    Entries are joint weighted log likelihood ratios versus the null. A
    current-only response contributes the same amount throughout a row.
    The second control uses the same samples, but no bonus for a second fact.
    """
    n = grid.size
    if (
        current.shape != (n,)
        or history.shape != (n, n)
        or not np.isfinite(current).all()
        or not np.isfinite(history).all()
    ):
        raise ValueError("Expected finite current and history scores")
    bonus = _top(history, grid.capacity) if memory else np.zeros_like(history, bool)
    base = np.logaddexp(current[:, None], history)
    joint = np.logaddexp(current[:, None], history + log(2) * bonus)

    def select(x):
        mask = _top(x.ravel(), grid.capacity * n).reshape(x.shape)
        return mask.astype(np.int8) + (mask & bonus)

    return select(joint), select(base)


def energy(grid: Grid, x2: float, z2: float, dims: tuple[int, int]) -> int:
    """Sequential energy baseline under the same Gaussian measurement law."""
    p, q = dims
    if p + q == 0 or gammaincc((p + q) / 2, (x2 + z2) / 2) >= grid.alpha:
        return 0
    return 1 + int(q > 0 and gammaincc(q / 2, z2 / 2) < grid.alpha)
