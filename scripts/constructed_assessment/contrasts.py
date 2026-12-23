"""One reference experiment for any finite mixture of frozen ODE forecasts.

All arms receive the same synthetic null contrasts in the original coordinates.
The observed row and cell are inserted at (0, 0). The outer test never uses a
permutation of time points or treats all pairs as independent.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import log, log1p

import numpy as np
from scipy.special import logsumexp

from scripts.graph_release.bayes import Branch
from scripts.ordered_assessment import geometry, ordered, predictive

from .models import Menu

NUMERICAL = (ArithmeticError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Density:
    """Ratio N(mean,I+LL') / N(0,I) including a possibly unrelated offset."""

    projection: np.ndarray
    slope: np.ndarray
    offset: float

    @classmethod
    def build(cls, mean: np.ndarray, factors: np.ndarray) -> Density:
        if (
            mean.ndim != 1
            or factors.ndim != 2
            or len(mean) != len(factors)
            or not np.isfinite(mean).all()
            or not np.isfinite(factors).all()
        ):
            raise ValueError("Invalid forecast distribution")
        u, s, _ = np.linalg.svd(factors, full_matrices=False)
        proj = u * (s / np.hypot(1, s))
        slope = mean - proj @ (mean @ proj)
        offset = -0.5 * float(mean @ slope) - float(np.log(np.hypot(1, s)).sum())
        return cls(proj, slope, offset)

    def score(self, x: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
        """Use each X once across columns. Z is fresh in every cell."""
        r = x.shape[-1]
        w = x @ self.projection[:r]
        score = self.offset + x @ self.slope[:r]
        if z is not None:
            if z.ndim != 3 or len(z) != len(x) or z.shape[2] + r != len(self.slope):
                raise ValueError("Different contrast geometry")
            v = z.reshape(z.shape[0] * z.shape[1], z.shape[2])
            tail = (v @ self.projection[r:]).reshape((*z.shape[:2], w.shape[-1]))
            w = w[:, None, :] + tail
            score = score[:, None] + (v @ self.slope[r:]).reshape(z.shape[:2])
        elif r != len(self.slope):
            raise ValueError("Missing contrast block")
        return score + 0.5 * np.einsum("...j,...j->...", w, w)


def _eliminated(value: np.ndarray, ref: np.ndarray) -> None:
    if np.any(np.abs(value) > 1e-9 * (1 + np.max(abs(ref), initial=0.0))):
        raise ValueError("Projected law violates its declared class")


def project(law: Branch, kind: str, maps: tuple) -> Density:
    """Verify implications on both the mean and every uncertainty direction."""
    u, v = maps
    basis = np.column_stack((law.mu, law.loadings))
    x, z = u @ basis, v @ basis
    if kind == "H":
        a = np.vstack([x, z])
    elif kind in {"N", "C"}:
        _eliminated(z, basis)
        if kind == "N":
            _eliminated(x, basis)
        a = x
    else:
        raise ValueError("Unknown dependence")
    return Density.build(a[:, 0], a[:, 1:])


def active(menu: Menu):
    entries = [m for m in menu if m.label != "N"]
    if not entries:
        return []
    norm = float(logsumexp([m.logweight for m in entries]))
    return [(m, m.logweight - norm) for m in entries]


@dataclass(frozen=True)
class Table:
    x2: np.ndarray
    z2: np.ndarray
    dims: tuple[int, int]
    ratios: dict[str, np.ndarray]


def draw(
    maps: tuple,
    b: np.ndarray,
    banks: dict[str, Menu],
    size: int,
    rng: np.random.Generator,
) -> Table:
    """Draw in bounded chunks to avoid storing a full vector in every cell."""
    if not np.isfinite(b).all() or b.ndim != 1 or size < 2:
        raise ValueError("Invalid reference sample")
    observed_x, observed_z = (m @ b for m in maps)
    p, q = len(observed_x), len(observed_z)
    x = rng.standard_normal((size, p))
    x[0] = observed_x
    ratios = {}
    repeated = {}
    memory = {}
    for menu in banks.values():
        for m in menu:
            key = m.law.name
            if key in repeated:
                if m.law is not repeated[key]:
                    raise ValueError("Forecast identity reused by another model")
                continue
            repeated[key] = m.law
            f = project(m.law, m.label, maps)
            if m.label == "C":
                ratios[key] = f.score(x)
            elif m.label == "H":
                memory[key] = f
                ratios[key] = np.empty((size, size))
    z2 = np.empty((size, size))
    for start in range(0, size, 20):
        rows = slice(start, start + 20)
        z = rng.standard_normal((len(x[rows]), size, q))
        if start == 0:
            z[0, 0] = observed_z
        z2[rows] = np.einsum("ijk,ijk->ij", z, z)
        for key, f in memory.items():
            ratios[key][rows] = f.score(x[rows], z)
    return Table(np.einsum("ij,ij->i", x, x), z2, (p, q), ratios)


def mixture(table: Table, menu: Menu, reserve: float) -> tuple[np.ndarray, np.ndarray]:
    """A reserve may find unmodelled effects. It carries no posterior on graphs."""
    p, q = table.dims
    if not 0 < reserve < 1 or not active(menu):
        raise ValueError("No active alternative or invalid reserve")
    c = log(reserve / 2) + predictive._wide(table.x2, p)
    h = log(reserve / 2) + predictive._wide(table.x2[:, None] + table.z2, p + q)
    for model, w in active(menu):
        val = log1p(-reserve) + w + table.ratios[model.law.name]
        if model.label == "C":
            c = np.logaddexp(c, val)
        else:
            h = np.logaddexp(h, val)
    return c, h


def decide(table: Table, menu: Menu, grid: ordered.Grid, reserve: float) -> dict:
    if not sum(table.dims) or not active(menu):
        return {
            "depth": 0,
            "reason": "no_contrasts" if not sum(table.dims) else "no_active_model",
        }
    c, h = mixture(table, menu, reserve)
    memory = bool(table.dims[1])
    action, _ = ordered.allocation(grid, c, h, memory=memory)
    bonus = ordered._top(h, grid.capacity) if memory else np.zeros_like(h, bool)
    joint = np.logaddexp(c[:, None], h + log(2) * bonus)
    if np.count_nonzero(action) > grid.capacity * grid.size or np.any(
        (action == 2).sum(1) > grid.capacity
    ):
        raise ArithmeticError("Decision capacity exceeded")
    return {
        "depth": int(action[0, 0]),
        "rank": int((joint >= joint[0, 0]).sum()),
        "history_rank": int((h[0] >= h[0, 0]).sum()) if memory else None,
        "allocations": int((action > 0).sum()),
        "max_history_per_row": int((action == 2).sum(axis=1).max()),
        "log_c": float(c[0]),
        "log_h": float(h[0, 0]),
    }


def assess(
    g: geometry.Geometry,
    b: np.ndarray,
    banks: dict[str, Menu],
    cfg: dict,
    rng: np.random.Generator,
):
    """Use one reference grid, isolating any numerical failures by menu."""
    initial = deepcopy(rng)
    grid = ordered.Grid(cfg["size"], cfg["alpha"])
    try:
        table = draw(g.basis(), b, banks, grid.size, rng)
    except NUMERICAL:
        table = None
    decisions = {}
    for name, menu in banks.items():
        try:
            sample = table or draw(
                g.basis(), b, {name: menu}, grid.size, deepcopy(initial)
            )
            decisions[name] = decide(sample, menu, grid, cfg["reserve"])
        except NUMERICAL:
            decisions[name] = {"depth": 0, "reason": "numerical_failure"}
    x, z = (a @ b for a in g.basis())
    decisions["energy"] = {
        "depth": ordered.energy(grid, float(x @ x), float(z @ z), g.dimensions)
    }
    if not sum(g.dimensions):
        decisions["energy"]["reason"] = "no_contrasts"
    return decisions
