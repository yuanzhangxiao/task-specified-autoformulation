"""Paired, system-level analysis of locked outcomes and training opportunity."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby

import numpy as np

from scripts.transfer_hybrid import compare, fit

DRAWS = 10_000
SEED = 20261225
SIMULATED = ("included", "outside", "transfer")


def mean(v):
    if not len(v):
        raise ValueError("Missing observations")
    return math.fsum(map(float, v)) / len(v)


def directions(a, b):
    if len(a) != len(b) or not len(a):
        raise ValueError("Paired measurements required")
    return Counter(
        compare.direction(float(u), float(v)) for u, v in zip(a, b, strict=True)
    )


def interval(delta, samples):
    """Mean paired difference. The bootstrap unit is a whole system."""
    if samples is None:
        return None
    x = np.asarray(delta, float)
    if len(x) != samples.shape[1] or not np.isfinite(x).all():
        raise ValueError("Paired resampling error")
    return np.quantile(np.mean(x[samples], axis=1), [0.025, 0.975]).tolist()


def paired(a, b, samples=None):
    counts = directions(a, b)
    diff = np.subtract(a, b)
    return {
        "mean": mean(diff),
        "ci": interval(diff, samples),
        **{c: counts[c] for c in ("lower", "tie", "higher")},
    }


def stratified(strata: list[str], draws: int = DRAWS) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    if not strata or draws < 1:
        raise ValueError("Empty bootstrap")
    # Canonical ordering at call sites. Resample within each stratum only.
    blocks = [np.flatnonzero(np.asarray(strata) == g) for g in sorted(set(strata))]
    return np.concatenate(
        [rng.choice(idx, size=(draws, len(idx))) for idx in blocks], axis=1
    )


def binary_kl(x: float, y: float) -> float:
    """Bernoulli relative entropy, including the zero-event limit."""
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Invalid probability")
    if x == y:
        return 0.0
    if y == 0.0 or y == 1.0:
        return math.inf
    return (x * math.log(x / y) if x else 0.0) + (
        (1 - x) * math.log((1 - x) / (1 - y)) if x < 1 else 0.0
    )


def upper_risk(failures: int, n: int, alpha: float = 0.05) -> float:
    """Invert a one-sided Chernoff bound for independent nonidentical systems."""
    if n < 1 or not 0 <= failures <= n or not 0 < alpha < 1:
        raise ValueError("Invalid risk bounds")
    p = failures / n
    lo, hi = p, 1.0
    for _ in range(64):
        center = (lo + hi) / 2
        if n * binary_kl(p, center) > -math.log(alpha):
            hi = center
        else:
            lo = center
    return hi


def within(value, lower):
    """The prespecified tolerance applies to losses in their respective units."""
    return value <= lower + fit.tolerance(lower)


def by_system(items):
    """Group by record owner. Do not pool repeated outputs or seeds."""

    def token(row):
        return row["group"], row["system"]

    for label, group in groupby(sorted(items, key=token), key=token):
        rows = sorted(group, key=lambda x: (x["output"], x["seed"]))
        expected = [
            (i, s)
            for i in range(1 + max(x["output"] for x in rows))
            for s in sorted({x["seed"] for x in rows})
        ]
        if [(x["output"], x["seed"]) for x in rows] != expected:
            raise ValueError("Missing or duplicated system member")
        yield label, rows
