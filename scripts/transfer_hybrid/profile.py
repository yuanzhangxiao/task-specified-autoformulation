"""Fit one graph edit by profiling joint output gains and searching dynamic rates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from . import modes as m
from . import operators as op
from .screen import rate_limits

LIMIT = 24
RANK_TOL = 1e-8


def gains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Column scaling keeps the rank check invariant to the units of a gain."""
    lengths = np.linalg.norm(x, axis=0)
    if np.min(lengths) <= 1e-14:
        raise ValueError("Inactive response term")
    b, _, rank, _ = np.linalg.lstsq(x / lengths, y.ravel(), rcond=RANK_TOL)
    if rank != len(lengths):
        raise ValueError("Indistinguishable contributions")
    coeff = b / lengths
    if not np.isfinite(coeff).all():
        raise ValueError("Invalid joint coefficients")
    return coeff


@dataclass(frozen=True)
class Fit:
    term: m.Term
    mse: float
    gains: tuple[float, ...]


@dataclass(frozen=True)
class Profile:
    best: Fit | None
    evaluations: int
    invalid: int
    trace: tuple[Fit | None, ...]

    def prefix(self, n: int) -> Profile:
        """Reuse only already paid evaluations at the paired smaller budget."""
        if not 1 <= n <= self.evaluations:
            raise ValueError("Invalid shared evaluation limit")
        rows = self.trace[:n]
        live = [v for v in rows if v is not None]
        best = min(live, key=lambda v: v.mse, default=None)
        return Profile(best, n, n - len(live), rows)


class Projection:
    """Reusable QR subspace for exactly minimizing squared error at fixed rates."""

    def __init__(self, inputs: dict, active: tuple, y: np.ndarray):
        self.inputs = inputs
        matrix = m.matrix(inputs, active)
        self.q, self.r = np.linalg.qr(matrix, mode="reduced")
        self.y = y.ravel()
        self.target = self.q.T @ self.y
        self.res = self.y - self.q @ self.target

    def solve(self, t: m.Term):
        if not m.ordinary(t) and not op.admissible(t.op, t.scale):
            return None
        try:
            col = m.column(self.inputs[t.driver], t).ravel()
        except (ValueError, ArithmeticError):
            return None
        projected = self.q.T @ col
        delta = col - self.q @ projected
        norm2 = float(delta @ delta)
        if norm2 < max(1e-26, RANK_TOL * float(col @ col)):
            return None
        gain = float(delta @ self.res) / norm2
        common = solve_triangular(
            self.r, self.target - projected * gain, check_finite=False
        )
        err = self.res - gain * delta
        value = float(err @ err) / len(err)
        coeff = (*common.tolist(), gain)
        if not np.isfinite(value) or not np.isfinite(coeff).all():
            return None
        return Fit(t, value, coeff)


def coordinates(t, n):
    """Positive search coordinates. Already chosen modes stay fixed."""
    axes = {}
    if t.mode not in m.FIXED:
        axes["rate"] = rate_limits(n)
    if op.variable(t.op):
        axes["scale"] = op.RANGE
    if t.mode in m.DAMPED:
        axes["zeta"] = (0.017, 0.94)
    return axes


def search(model: Projection, t: m.Term, n: int) -> Profile:
    """Spend no duplicate trials at clipped bounds. A fixed column needs one solve."""
    axes = coordinates(t, n)
    visited = set()
    trace = []
    invalid = 0
    best = None

    def trial(x):
        nonlocal best, invalid
        if x in visited or len(visited) >= LIMIT:
            return
        visited.add(x)
        fit = model.solve(x)
        trace.append(fit)
        if fit is None:
            invalid += 1
        elif best is None or fit.mse < best.mse:
            best = fit

    trial(t)
    if axes:
        widths = {
            "rate": 0.65 if t.mode not in m.DAMPED else 0.32,
            "scale": 1.15,
            "zeta": 1.1,
        }
        for j in range(LIMIT):
            current = t if best is None else best.term
            before = len(visited)
            for name, bounds in axes.items():
                center = getattr(current, name)
                for sign in (1, -1):
                    level = center * np.exp(sign * widths[name])
                    point = float(np.clip(level, *bounds))
                    trial(current.unit(**{name: point}))
            if len(visited) >= LIMIT:
                break
            if best is None or best.term == current or len(visited) == before:
                widths = {k: v * 0.5 for k, v in widths.items()}
            elif j % 2 == 1:
                widths = {k: v * 0.78 for k, v in widths.items()}
    return Profile(best, len(visited), invalid, tuple(trace))
