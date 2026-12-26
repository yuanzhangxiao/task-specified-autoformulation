"""Check fitted input use by changing only the supplied drives of omitted events.

A nonzero response is a witness in a fitted model. A finite set of null probes
does not prove invariance. No counterfactual is treated as observed evidence.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import islice

import numpy as np

from .grammar import Program
from .numerics import Fold, Prediction
from .selection import Grid, solver

ACTIVE = 1e-9


def perturb(f: Fold, source: str, magnitude: float) -> tuple[Fold, int]:
    """A fixed quantity is replaced throughout, a drive only in an early pulse."""
    x = f.signals[source].copy()
    if source in f.task.names("fixed_covariates"):
        x[~f.fit] = magnitude
        common = len(f.time)
    else:
        left = max(1, len(f.time) // 4)
        common = min(len(f.time) - 1, max(left + 1, len(f.time) // 2))
        x[~f.fit, left:common] = magnitude
    return replace(f, signals={**f.signals, source: x}, _memo={}), common


def simulate(grid: Grid, saved: dict, f: Fold) -> Prediction:
    """Keep the fitting rows and require exact equality of all parameters."""
    p = next(islice(grid(saved["settings"]), saved["index"], None))
    p.check(f)
    if (
        p.coefficients != saved["coefficients"]
        or p.rates != tuple(saved["rates"])
        or p.fit_score(f) != saved["error"]
    ):
        raise ArithmeticError("A change on omitted schedules changed the fit")
    return p


def probe(program: Program, f: Fold, saved: dict) -> dict:
    """Use the supplied range to probe fitted input activity."""
    if f.task != program.task:
        raise ValueError("Incompatible task")
    parents = sorted({a["parent"] for a in saved["arms"].values() if a["parent"]})
    sources = sorted(
        {
            fact.source
            for r in program.requirements
            for fact in r.facts
            if fact.source in f.signals
        }
    )
    results = {}
    for x in sources:
        low = float(f.signals[x].min())
        high = float(f.signals[x].max())
        summary = {
            "varied_on_fit": bool(np.ptp(f.signals[x][f.fit])),
            "range": [low, high],
            "effects": {},
        }
        results[x] = summary
        if low == high:
            summary["status"] = "no_supplied_variation"
            continue
        summary["status"] = "tested"
        left, j = perturb(f, x, low)
        right, _ = perturb(f, x, high)
        procedures = (solver(left), solver(right))
        for tag in parents:
            b = saved["selected"][tag]
            a1, a2 = (
                simulate(op, b, fold)
                for op, fold in zip(procedures, (left, right), strict=True)
            )
            labels = {}
            for y, scale in f.scales.items():
                delta = np.abs((a2.values[y] - a1.values[y])[~f.fit])
                peak = float(delta.max())
                labels[y] = {
                    "maximum": peak,
                    "relative": peak / scale,
                    "status": (
                        "zero"
                        if peak == 0
                        else "active"
                        if peak / scale > ACTIVE
                        else "near_zero"
                    ),
                    "after_return": float(delta[:, j:].max())
                    if j < len(f.time)
                    else None,
                }
            summary["effects"][tag] = labels
    return results
