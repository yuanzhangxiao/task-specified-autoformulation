"""A problem-independent summary of how a local rate change affects trajectories.

All arrays have rows ordered by training event, time after initialization
and output. Levels instead have one row per sample, shared by its outputs.
Only simulated states or supplied inputs can define the local coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np

from scripts.curve_families.information import basis, component

DEGREE = 5
PENALTY = 1e-4
MAX_REPORT = 3
# For each term, list the indices of its arguments, repeated by exponent.
Term = tuple[int, ...]


def powers(count: int) -> tuple[Term, ...]:
    """Pure powers and mixed powers of two coordinates up to the same degree."""
    pure = [(i,) * d for i in range(count) for d in range(1, DEGREE + 1)]
    mixed = [
        (i,) * a + (j,) * (d - a)
        for i, j in combinations(range(count), 2)
        for d in range(2, DEGREE + 1)
        for a in range(1, d)
    ]
    return tuple(pure + mixed)


@dataclass(frozen=True)
class Panel:
    """Derivatives with respect to existing gains and zero-weight probes."""

    names: tuple[str, ...]
    levels: np.ndarray
    sizes: tuple[int, ...]
    outputs: int
    residual: np.ndarray
    gains: np.ndarray
    columns: np.ndarray

    def __post_init__(self):
        n, p = sum(self.sizes), len(self.names)
        if (
            p == 0
            or p != len(set(self.names))
            or not self.sizes
            or self.outputs < 1
            or any(k < 1 or k % self.outputs for k in self.sizes)
            or self.levels.shape != (n // self.outputs, p)
            or self.gains.ndim != 2
            or self.gains.shape[0] != n
            or self.residual.shape != (n,)
            or self.columns.shape != (n, len(powers(p)))
            or not all(
                np.isfinite(x).all()
                for x in (self.levels, self.residual, self.gains, self.columns)
            )
        ):
            raise ValueError("Unaligned or nonfinite training summary")


def projection(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Remove local changes that could instead be explained by a gain refit."""
    q = basis(panel.gains)
    r = panel.residual - component(q, panel.residual)
    z = panel.columns - component(q, panel.columns)
    z[:, np.linalg.norm(z, axis=0) <= 1e-9 * np.linalg.norm(panel.columns, axis=0)] = 0
    return r, z


def alignment(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Signed square root of the fraction recoverable by a single free gain."""
    den = np.linalg.norm(z, axis=0) * np.linalg.norm(r)
    return np.clip(
        np.divide(z.T @ r, den, out=np.zeros_like(den), where=den > 0), -1, 1
    )


def _ridge(gram: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """One dimensionless regularizer stabilizes correlated rate directions."""
    largest = float(np.max(np.diag(gram)))
    if largest <= 0:
        return np.zeros_like(cross)
    return np.linalg.solve(gram + PENALTY * largest * np.eye(len(cross)), cross)


def _profile(
    r: np.ndarray,
    z: np.ndarray,
    sizes: tuple[int, ...],
    terms: tuple[Term, ...],
    ids: tuple[int, ...],
) -> dict:
    """Compare a one- or two-coordinate correction with an additive fit.

    Omission concerns the projected linear problem, conditional on the
    common parent and full training projection. This is a stability summary.
    """
    subset = [i for i, term in enumerate(terms) if set(term) <= set(ids)]
    selected = [terms[i] for i in subset]
    pure = sum(len(set(t)) == 1 for t in selected)
    x = z[:, subset]
    blocks = []
    for a, b in pairwise(np.cumsum((0, *sizes))):
        u = x[a:b]
        blocks.append((u.T @ u, u.T @ r[a:b], u, r[a:b]))
    all_gram = sum(g for g, *_ in blocks)
    coef = _ridge(all_gram, x.T @ r)
    original = float(r @ r)
    delta, stable = 0.0, 0
    if len(blocks) > 1:
        for k, (_, _, held, target) in enumerate(blocks):
            gram = sum(b[0] for i, b in enumerate(blocks) if i != k)
            cross = sum(b[1] for i, b in enumerate(blocks) if i != k)
            err = target - held @ _ridge(gram, cross)
            base = target
            if pure < len(selected):
                base = target - held[:, :pure] @ _ridge(
                    gram[:pure, :pure], cross[:pure]
                )
            change = float(base @ base - err @ err)
            delta += change
            stable += int(change > max(1e-16, original * 1e-10))
    return {
        "ids": ids,
        "terms": selected,
        "coef": coef,
        "added_gain": delta / original if len(blocks) > 1 else None,
        "events_improved": stable if len(blocks) > 1 else None,
    }


def _surface(panel: Panel, fit: dict) -> dict:
    """Show an estimated correction only in occupied regions of the inputs."""
    ids = fit["ids"]
    resolution = 7 if len(ids) == 2 else 9
    axes, assignment = [], []
    for i in ids:
        v = panel.levels[:, i]
        axis = np.linspace(min(0.0, v.min()), max(0.0, v.max()), resolution)
        axes.append(axis)
        assignment.append(np.digitize(v, (axis[1:] + axis[:-1]) / 2))
    cells = np.ravel_multi_index(assignment, (resolution,) * len(ids))
    count = np.bincount(cells, minlength=resolution ** len(ids))
    grid = np.meshgrid(*axes, indexing="ij")
    coords = dict(zip(ids, (g.ravel() for g in grid), strict=True))
    factors = np.column_stack(
        [np.prod([coords[i] for i in t], axis=0) for t in fit["terms"]]
    )
    values = factors @ fit["coef"]
    scale = np.max(np.abs(values[count > 0]))
    if scale > 0:
        values /= scale
    shape = (resolution,) * len(ids)
    data = np.array(
        [round(float(v), 3) if n else None for v, n in zip(values, count, strict=True)],
        dtype=object,
    )
    return {
        "arguments": [panel.names[i] for i in ids],
        "axis": [np.round(axis, 4).tolist() for axis in axes],
        "relative_rate": data.reshape(shape).tolist(),
        "sample_counts": count.reshape(shape).tolist(),
        "omission_gain": None
        if fit["added_gain"] is None
        else round(fit["added_gain"], 5),
        "events_improved": fit["events_improved"],
    }


def describe(panel: Panel) -> dict:
    """Compute summaries without using labels, task text, or later fit results."""
    terms = powers(len(panel.names))
    r, z = projection(panel)
    total = float(panel.residual @ panel.residual)
    if float(r @ r) <= max(1e-16, 1e-10 * total):
        return {"status": "no appreciable residual after gain adjustment"}
    scores = dict(zip(terms, alignment(r, z), strict=True))
    singles, pairs = [], []
    for i in range(len(panel.names)):
        singles.append(((i,), [scores[(i,) * j] for j in (1, 2, 3)]))
    for i, j in combinations(range(len(panel.names)), 2):
        pairs.append(((i, j), [scores[i, j], scores[i, i, j], scores[i, j, j]]))
    evidence = {
        "status": "estimated",
        "events": len(panel.sizes),
        "signed": {},
        "profiles": {},
    }
    for tag, group in (("one", singles), ("two", pairs)):
        order = sorted(group, key=lambda t: (-max(map(abs, t[1])), t[0]))
        evidence["signed"][tag] = [
            [[panel.names[i] for i in ids], np.round(val, 4).tolist()]
            for ids, val in order[:MAX_REPORT]
        ]
        options = [_profile(r, z, panel.sizes, terms, ids) for ids, _ in group]
        if options:
            pick = max(options, key=lambda a: a["added_gain"] or 0)
            evidence["profiles"][tag] = _surface(panel, pick)
    return evidence
