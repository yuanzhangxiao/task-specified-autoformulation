"""Compare a gridded search with pruning and continuous gap certificates."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from scripts.nonlinear_response import DOMAIN, PAD, Panel, Surface


class Cell(NamedTuple):
    p0: float
    p1: float
    q0: float
    q1: float

    def split(self) -> Iterator[Cell]:
        """Bisect both logarithmic coordinates, preserving every boundary."""
        u, v = (self.p0 + self.p1) / 2, (self.q0 + self.q1) / 2
        for a, b in ((self.p0, u), (u, self.p1)):
            for c, d in ((self.q0, v), (v, self.q1)):
                yield Cell(a, b, c, d)


def grid(
    panel: Panel, divisions: int, *, prune: bool, tile: int = 8
) -> tuple[dict, np.ndarray, list]:
    """Return the best grid fit, computed scores and every discarded rectangle."""
    if any(type(n) is not int or n < 1 or n & (n - 1) for n in (divisions, tile)):
        raise ValueError("Use positive powers of two")
    surface = Surface(panel)
    p0, p1, q0, q1 = DOMAIN
    ps = np.linspace(p0, p1, divisions + 1).tolist()
    qs = np.linspace(q0, q1, divisions + 1).tolist()
    discarded = []
    if prune:
        # Find an early feasible score without depending on traversal order.
        stride = max(1, divisions // 8)
        for p in ps[::stride]:
            surface.visit(p, qs[::stride])

    def visit(i, j, n):
        if prune:
            floor = surface.lower((ps[i], ps[i + n], qs[j], qs[j + n]))
            if floor > surface.best[0] + PAD:
                discarded.append((i, j, n, floor))
                return
            if n > tile:
                h = n // 2
                for a in (i, i + h):
                    for b in (j, j + h):
                        visit(a, b, h)
                return
        for p in ps[i : i + n + 1]:
            surface.visit(p, qs[j : j + n + 1])

    visit(0, 0, divisions)
    scores = np.full((divisions + 1, divisions + 1), np.nan)
    ii = {p: i for i, p in enumerate(ps)}
    jj = {q: j for j, q in enumerate(qs)}
    for (p, q), (loss, _) in surface.values.items():
        scores[ii[p], jj[q]] = loss
    return surface.result(), scores, discarded


def audit(full, screened) -> dict:
    """Exhaustively check every excluded grid point after both searches."""
    a, x, _ = full
    b, y, dropped = screened
    if (
        x.shape != y.shape
        or not np.isfinite(x).all()
        or any(a[k] != b[k] for k in ("log2_rate", "log2_k", "gain", "loss"))
    ):
        raise ValueError("Different grid result")
    have = np.isfinite(y)
    if not np.array_equal(x[have], y[have]):
        raise ValueError("Recomputed profiles differ")
    covered = have.copy()
    for i, j, n, floor in dropped:
        block = np.s_[i : i + n + 1, j : j + n + 1]
        if not a["loss"] < floor <= np.min(x[block]):
            raise ValueError("Unverified skip")
        covered[block] = True
    if not covered.all() or int(have.sum()) != b["profiles"]:
        raise ValueError("Missing coverage")
    return {
        "full": a,
        "screen": b,
        "skipped": int(x.size - have.sum()),
        "rectangles": len(dropped),
    }


def continuous(panel: Panel, tolerance: float, budget: int) -> dict:
    """Bound the continuous optimum by refining the least resolved competitor.

    Keep the stronger ancestral lower bound to ensure monotone progress.
    A budget stop always returns the achieved gap, even if too wide.
    """
    if (
        not math.isfinite(tolerance)
        or tolerance < 0
        or type(budget) is not int
        or budget < 1
    ):
        raise ValueError("Expected a finite tolerance and a positive cell budget")
    s = Surface(panel)
    root = Cell(*DOMAIN)
    queue = [(s.lower(root), root)]
    trace = []
    limit = 1
    while True:
        low, cell = queue[0]
        if low > s.best[0]:
            raise ArithmeticError("Lost feasible bound")
        gap = s.best[0] - low
        hit = gap <= tolerance
        done = hit or s.bounds + 4 > budget or cell.p1 - cell.p0 < 1e-10
        if s.bounds >= limit or done:
            trace.append([s.bounds, low, s.best[0]])
            limit *= 2
        if done:
            return s.result() | {"lower": low, "gap": gap, "met": hit, "trace": trace}
        heapq.heappop(queue)
        for child in cell.split():
            v = max(low, s.lower(child))
            heapq.heappush(queue, (v, child))


def local(panel: Panel) -> dict:
    """An inexpensive single continuous search with no global guarantee."""
    from scipy.optimize import minimize

    s = Surface(panel)

    def objective(point):
        p, q = map(float, point)
        s.visit(p, [q])
        return s.values[p, q][0]

    a, b, c, d = DOMAIN
    result = minimize(
        objective,
        [(a + b) / 2, (c + d) / 2],
        bounds=[(a, b), (c, d)],
        method="L-BFGS-B",
        options={"maxiter": 60, "ftol": 1e-12},
    )
    return s.result() | {"success": bool(result.success)}
