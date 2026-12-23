"""Two orthogonal sets of contrasts implied by ordered restrictions on a graph."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular, toeplitz
from scipy.sparse import csr_matrix, vstack


def _codes(keys) -> list[int]:
    """Intern exact design prefixes without rounding or comparing target values."""
    seen = {}
    return [seen.setdefault(k, len(seen)) for k in keys]


@dataclass(frozen=True)
class Difference:
    time: int
    left: tuple[int, ...]
    right: tuple[int, ...]


@dataclass(frozen=True)
class Geometry:
    """A basis for the additional mean directions at each level of a nested model."""

    current: tuple[Difference, ...]
    memory: tuple[Difference, ...]
    events: int
    steps: int

    @property
    def dimensions(self) -> tuple[int, int]:
        return len(self.current), len(self.memory)

    def _rows(self, block: tuple[Difference, ...]) -> csr_matrix:
        rows, cols, data = [], [], []
        for r, diff in enumerate(block):
            m, n = len(diff.left), len(diff.right)
            for group, a in ((diff.left, 1 / m), (diff.right, -1 / n)):
                for i in group:
                    rows.append(r)
                    cols.append(i * self.steps + diff.time - 1)
                    data.append(a / np.sqrt(1 / m + 1 / n))
        return csr_matrix(
            (data, (rows, cols)), shape=(len(block), self.events * self.steps)
        )

    def basis(self, rho: float = 0.0) -> tuple:
        """Whiten memory first so it stays a valid comparison under current-only."""
        _check_correlation(rho)
        x, z = self._rows(self.current), self._rows(self.memory)
        if not rho or not sum(self.dimensions):
            return x, z
        # Each event has independent stationary errors on its post-start samples.
        b = vstack([z, x]).toarray()
        block = toeplitz(rho ** np.arange(self.steps))
        cb = (b.reshape(-1, self.steps) @ block).reshape(b.shape)
        chol = np.linalg.cholesky(cb @ b.T)
        w = solve_triangular(chol, b, lower=True)
        n = len(self.memory)
        return w[n:], w[:n]


def _splits(groups: list[list[int]], labels: list, time: int):
    """Weighted Helmert rows for every split of a class into smaller classes."""
    children, contrasts = [], []
    for parent in groups:
        parts = defaultdict(list)
        for e in parent:
            parts[labels[e]].append(e)
        previous = []
        for child in parts.values():
            children.append(child)
            if previous:
                contrasts.append(Difference(time, tuple(previous), tuple(child)))
            previous.extend(child)
    return children, contrasts


def build(x: np.ndarray, query: int, context: list | None = None) -> Geometry:
    """Match all other histories through each common time and all initial data.

    x has shape (events, supplied histories, time including start). Other
    histories include every supplied auxiliary. Context includes exact target
    starts and all fixed covariates. The caller guarantees common preparation.
    """
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 3
        or not x.shape[0]
        or x.shape[2] < 2
        or type(query) is not int
        or not 0 <= query < x.shape[1]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid histories or query")
    count, _, t = x.shape
    if context is None:
        context = [()] * count
    if len(context) != count:
        raise ValueError("Missing start context")
    others = np.delete(x, query, axis=1)
    q = x[:, query]
    base = _codes((context[i], tuple(x[i, :, 0])) for i in range(count))
    history = [0] * count
    current, memory = [], []
    for j in range(1, t):
        base = _codes((k, tuple(others[i, :, j])) for i, k in enumerate(base))
        parents = defaultdict(list)
        for i, k in enumerate(base):
            parents[k].append(i)
        refined, now = _splits(list(parents.values()), q[:, j], j)
        _, past = _splits(refined, history, j)
        history = _codes(zip(history, q[:, j], strict=True))
        current.extend(now)
        memory.extend(past)
    return Geometry(tuple(current), tuple(memory), count, t - 1)


def _check_correlation(rho: float) -> None:
    if not np.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("A stationary correlation must have magnitude below one")


def whiten(y: np.ndarray, steps: int, rho: float) -> np.ndarray:
    """Whiten an event-major vector or design matrix already divided by its SD."""
    _check_correlation(rho)
    if y.ndim not in (1, 2) or steps < 1 or len(y) % steps:
        raise ValueError("Inconsistent event clock")
    if not rho:
        return y
    a = np.asarray(y, float).reshape(-1, steps, *y.shape[1:])
    out = a.copy()
    out[:, 1:] = (a[:, 1:] - rho * a[:, :-1]) / np.sqrt(1 - rho**2)
    return out.reshape(y.shape)
