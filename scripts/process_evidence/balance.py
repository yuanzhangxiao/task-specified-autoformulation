"""Estimate candidate transformations from sums of adjacent observed changes.

These regressions nominate only. In particular they are not lower bounds on
continuous rollout error, and they never consume an event outside training.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import nnls

from scripts.feedback_paths.integrate import Data
from scripts.feedback_paths.public import Brief

from .coordinates import Link


@dataclass(frozen=True)
class Windows:
    left: np.ndarray
    right: np.ndarray
    steps: np.ndarray

    @classmethod
    def build(cls, sizes: np.ndarray):
        """Nonoverlapping intervals at each scale. Never cross a reset."""
        windows = []
        offset = 0
        for n in sizes:
            for width in sorted({1, int(np.ceil(np.sqrt(n))), int(n)}):
                windows.extend(
                    (offset + j, offset + min(n, j + width) - 1)
                    for j in range(0, n, width)
                )
            offset += n
        a, b = np.asarray(windows).T
        return cls(a, b, b - a + 1)

    def increment(self, a, b):
        return b[self.right] - a[self.left]

    def sum(self, terms):
        prefix = np.r_[0.0, np.cumsum(terms)]
        return prefix[self.right + 1] - prefix[self.left]


def screen(A, B, y):
    """Project off the free columns and solve a tiny nonnegative regression."""
    if not np.isfinite(y).all() or np.linalg.norm(y) < 1e-12:
        return None
    combined = np.column_stack([y, B])
    coef, _, rank, _ = np.linalg.lstsq(A, combined, rcond=1e-10)
    if rank < A.shape[1]:
        return None
    rest = combined - A @ coef
    try:
        slope, resid = nnls(rest[:, 1:], rest[:, 0])
    except RuntimeError:
        return None
    a, c = coef[:, 0] - coef[:, 1:] @ slope
    if slope[0] < 1.0e-8 or abs(c) < 1e-8 or not np.isfinite(resid):
        return None
    point = {"rate": a, "return": slope[0], "response": c}
    if slope.size > 1:
        point["third"] = slope[1]
    return float((resid / np.linalg.norm(y)) ** 2), point


def grid(data: Data, i: int):
    m = data.mesh.batch
    raw = np.unique(np.abs(np.r_[m.left[i], m.right[i]]))
    if len(raw) < 2:
        return ()
    positive = raw[raw > 0]
    widths = np.geomspace(max(1e-4, positive[0] / 2), max(1.0e-3, positive[-1] * 2), 7)
    grid = [("level", {})]
    for width in widths:
        for mode in ("sat", "asinh", "tanh", "log"):
            grid.append((mode, {"width": float(width)}))
        for gap in (0.5, 2.0, 10.0):
            grid.append(("ratio", {"width": float(width), "gap": float(gap)}))
    return grid


def starts(spec: Link, point: dict):
    """The second start dampens gains and varies the nonlinear scales."""
    lo, hi = spec.bounds()
    seed = np.array([point[k] for k in spec.names])
    factor = np.array(
        [2.0 if k in ("width", "margin", "gap") else 0.6 for k in spec.names]
    )
    return [np.clip(v, lo, hi).tolist() for v in (seed, seed * factor)]


def shortlist(b: Brief, data: Data, s: str, t: str):
    """Compare identity, unbounded and bounded observations with the same moments."""
    if b.y != (t,) or s not in b.u:
        return [], 0
    y0, y1 = data.prior[0], data.reference[0]
    j = b.u.index(s)
    m = data.mesh.batch
    u0, u1 = m.left[j], m.right[j]
    options = grid(data, j)
    if not options:
        return [], 0
    top = float(max(np.max(y0), np.max(y1), 1e-9))
    windows = Windows.build(m.sizes)
    # The sqrt factor is a design weight. It limits domination by long windows.
    w = windows.steps**-0.5
    duration = windows.sum(m.delta) * w
    links = [("linear", {})]
    if data.mesh.domains[0] == "positive" and min(np.min(y0), np.min(y1)) > 0:
        links.append(("log", {}))
        links.extend(
            ("odds", {"margin": float(x) * top}) for x in np.geomspace(1e-6, 0.1, 6)
        )
    images = {}
    shifts = {}
    terms = {}
    tested = 0
    best = {}
    for (mode, shape), (link, cap), f in product(
        options, links, ("linear", "quadratic", "cubic", "mixed")
    ):
        spec = Link(link, mode, f, top, s, t)
        try:
            spec.validate(b)
        except ValueError:
            continue
        images_key = (link, cap.get("margin"))
        if images_key not in images:
            images[images_key] = (
                windows.increment(spec.transform(y0, cap), spec.transform(y1, cap)) * w
            )
        input_key = (mode, *shape.values())
        if input_key not in shifts:
            shifts[input_key] = np.column_stack(
                (
                    duration,
                    w
                    * windows.increment(spec.change(u0, shape), spec.change(u1, shape)),
                )
            )
        if f not in terms:
            terms[f] = np.column_stack(
                [
                    -w * windows.sum(0.5 * (a + bv) * m.delta)
                    for a, bv in zip(spec.terms(y0), spec.terms(y1), strict=True)
                ]
            )
        result = screen(shifts[input_key], terms[f], images[images_key])
        tested += 1
        if result is None:
            continue
        score, fitted = result
        init = starts(spec, fitted | shape | cap)
        if not spec.equilibrium(spec.check(np.asarray(init[0]))):
            continue
        if spec not in best or best[spec][0] > score:
            best[spec] = (score, init)
    rows = sorted(
        ((score, spec, init) for spec, (score, init) in best.items()),
        key=lambda x: (x[0], x[1].cost, x[1].link, x[1].drive, x[1].feedback),
    )
    # Retain the winner from each admissible link, then rank by relative error.
    chosen = []
    seen = set()
    for rec in rows:
        if rec[1].link not in seen:
            chosen.append(rec)
            seen.add(rec[1].link)
    return [*chosen, *(v for v in rows if v not in chosen)], tested
