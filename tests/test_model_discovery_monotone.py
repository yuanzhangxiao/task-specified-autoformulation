"""Independent optimality checks with tied coordinates and unequal event grids."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from scripts.model_discovery.monotone import UNITS, Response


def oracle(x, v, w):
    """Exhaust consecutive partitions on tiny designs using exact rational costs."""
    groups = [[i for i, a in enumerate(x) if a == k] for k in sorted(set(x))]

    def average(g):
        return sum(v[i] * w[i] for i in g) / sum(w[i] for i in g)

    center = average(list(range(len(x))))
    variance = sum(w[i] * (v[i] - center) ** 2 for i in range(len(x)))
    candidates = []
    for breaks in product((False, True), repeat=len(groups) - 1):
        blocks = [groups[0].copy()]
        for j, cut in enumerate(breaks):
            if cut:
                blocks.append([])
            blocks[-1] += groups[j + 1]
        means = [average(g) for g in blocks]
        if means != sorted(means) and means != sorted(means, reverse=True):
            continue
        loss = sum(
            w[i] * (v[i] - m) ** 2
            for g, m in zip(blocks, means, strict=True)
            for i in g
        )
        candidates.append(loss / variance)
    return min(candidates)


def test_small_exact_exhaustive():
    rng = np.random.default_rng(667)
    for _ in range(64):
        x = rng.integers(-2, 3, 7)
        y = rng.normal(size=7)
        r = Response.build(y, [2, 5]).bound(x)
        exact = oracle(
            x, [Fraction(v) for v in y], [Fraction(1, 2)] * 2 + [Fraction(1, 5)] * 5
        )
        assert r["lower"] <= exact <= r["upper"]
        assert int(r["low_units"]) <= exact * UNITS <= int(r["high_units"])
        assert int(r["high_units"]) - int(r["low_units"]) <= len(x)


def test_independent_numeric_and_corner_cases():
    rng = np.random.default_rng(847)
    y = rng.normal(size=200)
    x = rng.permutation(len(y))
    a = Response.build(y, [40] * 5)
    m = min(
        np.mean(
            (isotonic_regression(y[np.argsort(x)], increasing=inc).x - y[np.argsort(x)])
            ** 2
        )
        / np.var(y)
        for inc in (True, False)
    )
    assert a.bound(x)["lower"] == pytest.approx(m)
    assert a.bound(-y)["upper"] == 0
    assert a.bound(np.zeros_like(x))["lower"] == pytest.approx(1)
    assert (
        Response.build(np.ones(7), [7]).bound(np.arange(7))["status"]
        == "constant_sensor"
    )
    with pytest.raises(ValueError):
        a.bound(np.ones(6))
    with pytest.raises(ValueError):
        Response.build(y, [199])
