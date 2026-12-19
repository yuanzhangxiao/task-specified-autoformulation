"""Diagnostics for rounding-sensitive scientific labels and extrapolation.

No role, channel, threshold or comparison is chosen from observed responses.
Compute squared relative distances to affine redundancy as exact rationals
of stored binary64 values. This reporting guard never selects a forecast.
"""

from __future__ import annotations

from fractions import Fraction
from math import exp, log

import numpy as np

from . import causal_assess, disclosure

TOLERANCE = Fraction(1, 2**48)
ROLES = ("inputs", "auxiliaries", "covariates")


def _integers(column: np.ndarray) -> list[int]:
    """Scale each column separately, preserving its span and relative distances."""
    pairs = [float(t).as_integer_ratio() for t in column]
    scale = max(pair[1] for pair in pairs)
    return [num * (scale // den) for num, den in pairs]


def distances(x: np.ndarray) -> tuple[Fraction, ...]:
    """Minimum squared relative change of each signal until affine dependence.

    Row-reduce [G | I] for G = X'X with one intercept. If column j occurs in
    a null vector, its distance is zero. Otherwise solve Gv=e_j with free
    variables zero. v/v[j] minimizes the squared residual at coefficient j=1.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Require finite aligned signals")
    m = x.shape[1] + 1
    cols = [[1] * len(x), *(_integers(col) for col in x.T)]
    gram = [[sum(a * b for a, b in zip(u, v, strict=True)) for u in cols] for v in cols]
    r = [
        [Fraction(q) for q in row] + [Fraction(i == j) for j in range(m)]
        for i, row in enumerate(gram)
    ]
    pivots = {}
    for j in range(m):
        i = len(pivots)
        a = next((k for k in range(i, m) if r[k][j]), None)
        if a is None:
            continue
        r[i], r[a] = r[a], r[i]
        r[i] = [val / r[i][j] for val in r[i]]
        for k in range(m):
            if i != k and r[k][j]:
                r[k] = [u - r[k][j] * v for u, v in zip(r[k], r[i], strict=True)]
        pivots[j] = i
    free = set(range(m)) - set(pivots)
    out = []
    for j in range(1, m):
        if j in free or any(r[pivots[j]][col] for col in free):
            out.append(Fraction(0))
        else:
            sq = 1 / (gram[j][j] * r[pivots[j]][m + j])
            if not 0 < sq <= 1:
                raise ArithmeticError("Invalid projection distance")
            out.append(sq)
    return tuple(out)


def _limits(values):
    return [float(min(values)), float(max(values))]


def monitor(designs: list[dict]) -> dict:
    """Include the physical magnitudes and the scope of the sensitivity check."""
    if not designs or any("targets" in d for d in designs):
        raise ValueError("Supply only event designs and measured starts")
    starts = {
        k: _limits([d["initial"][k] for d in designs])
        for k in sorted(designs[0]["initial"])
    }
    info = {}
    for role in ROLES:
        keys = sorted(designs[0][role])
        if any(sorted(d[role]) != keys for d in designs):
            raise ValueError("Inconsistent signal roles")
        if not keys:
            continue
        table = np.column_stack(
            [np.concatenate([np.atleast_1d(r[role][k]) for r in designs]) for k in keys]
        )
        for key, v, sq in zip(keys, table.T, distances(table), strict=True):
            if key in info:
                raise ValueError("Duplicate signal name")
            info[key] = {
                "role": role,
                "range": _limits(v),
                "relative_distance": exp(
                    0.5 * (log(sq.numerator) - log(sq.denominator))
                )
                if sq
                else 0.0,
                "sensitivity": "exact"
                if not sq
                else "rounding"
                if sq <= TOLERANCE**2
                else "unflagged",
            }
    return {
        "initial": starts,
        "signals": info,
        "relative_tolerance": float(TOLERANCE),
        "scope": "Relative Euclidean distance to an affine relation within one role. "
        "Only scalar ranges and selected equalities are checked at prediction time. "
        "Independent variation and safe extrapolation can remain unresolved.",
    }


def filter_report(c: dict, statements: dict, design: dict, rule: str) -> dict:
    """Withhold scientific probabilities and roster risks sensitive to an alias."""
    claims = causal_assess._statements(c)
    if set(claims) != set(statements) or rule not in ("gaussian", "paired"):
        raise ValueError("Unexpected scientific claims or procedure")
    out = {}
    flagged = {
        k: v["sensitivity"]
        for k, v in design["signals"].items()
        if v["sensitivity"] != "unflagged"
    }
    for k, h in claims.items():
        values = statements[k]
        affected = sorted(disclosure._sources(h).intersection(flagged))
        if affected:
            values = {**values, **disclosure.report_one(h, flagged, None, rule)}
            if all(flagged[a] == "rounding" for a in affected):
                values["status"] = "rounding_sensitive_design"
            values.pop("roster_design_risk", None)
        out[k] = values
    return out


def ranges(summary: dict, event: dict) -> dict:
    """Flag an extreme point in the original units. Do not condition on future y."""
    if "targets" in event:
        raise ValueError("Forecast outcomes are forbidden")
    starts = summary["initial"]
    return {
        "outside_initial_range": [
            k
            for k, (lo, hi) in sorted(starts.items())
            if not lo <= event["initial"][k] <= hi
        ],
        "outside_signal_range": [
            k
            for k, v in sorted(summary["signals"].items())
            if any(
                x < v["range"][0] or x > v["range"][1]
                for x in np.atleast_1d(event[v["role"]][k])
            )
        ],
    }
