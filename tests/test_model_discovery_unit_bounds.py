"""Validate exact convex calibration against an independent exhaustive search."""

import json
import random
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from scripts.model_discovery import unit_bounds


def pairwise(lo, hi, y):
    lines = [(0, 0)]
    for v, a, b in zip(y, lo, hi, strict=True):
        lines.extend(((a, -v), (-b, v)))
    gains = {Fraction(0), Fraction(1)}
    for (s, b), (t, d) in combinations(lines, 2):
        if s != t and (q := Fraction(b - d, t - s)) >= 0:
            gains.add(q)
    scores = {g: max(m * g + b for m, b in lines) for g in gains}
    floor = min(scores.values())
    return floor, any(g > 0 and value == floor for g, value in scores.items())


def test_exhaustive_breakpoints_include_signed_intervals_and_nonattainment():
    rng = random.Random(8346)
    for _ in range(350):
        n = rng.randrange(1, 8)
        lo = [rng.randrange(-5, 6) for _ in range(n)]
        hi = [a + rng.randrange(0, 4) for a in lo]
        s = [rng.randrange(-6, 7) for _ in lo]
        limit = rng.randrange(8)
        optimum, attains = pairwise(lo, hi, s)
        answer = unit_bounds.estimate(lo, hi, s, limit)
        assert unit_bounds.allowed(lo, hi, s, limit) == answer["query"]["gain"]
        assert Fraction(answer["error"]["exact"]) == optimum
        assert attains == answer["attained"]
        assert answer["query"]["possible"] == (
            optimum < limit or (optimum == limit and attains)
        )
        assert 1 <= len(answer["witness"]) <= 2
        if attains:
            g = answer["gain_at_floor"]
            candidate = Fraction(g["lower"]) or Fraction(g["upper"] or 1)
            assert candidate > 0 and all(
                a * candidate - y <= optimum and y - b * candidate <= optimum
                for a, b, y in zip(lo, hi, s, strict=True)
            )
        witness = sorted(
            (Fraction(x["slope"]), Fraction(x["offset"])) for x in answer["witness"]
        )
        if len(witness) == 1:
            ((m, b),) = witness
            assert m >= 0 and b == optimum
        else:
            (a, b), (c, d) = witness
            assert a < 0 < c and (b * c - d * a) / (c - a) == optimum


def test_sign_zeros_roundoff_and_scaling():
    exact = unit_bounds.estimate([-1, 0, 2], [-1, 0, 2], [-3, 0, 6], 0)
    assert exact["attained"] and exact["query"]["gain"] == {
        "lower": "3",
        "upper": "3",
        "open_lower": False,
    }
    wrong = unit_bounds.estimate([1, 2], [1, 2], [-1, -2], 2)
    assert not wrong["attained"] and not wrong["query"]["possible"]
    assert unit_bounds.estimate([1, 2], [1, 2], [-1, -2], 2.1)["query"]["possible"]
    assert not unit_bounds.estimate([0], [0], [0], 0)["informative"]
    z = unit_bounds.estimate([0, 1], [0, 1], [4, 3], 4)
    assert z["error"]["value"] == 4 and z["query"]["possible"]
    y = unit_bounds.estimate([1, 1], [1, 1], [float(np.nextafter(0.0, 1.0)), 0], 0.0)
    assert y["error"]["value"] is None and not y["query"]["possible"]
    assert Fraction(y["error"]["exact"]) > 0
    json.dumps(y, allow_nan=False)


def test_bad_budget_and_malformed_intervals():
    for budget in (True, -1.0, float("nan"), float("inf"), "1", 10**400):
        with pytest.raises(ValueError, match="allowance"):
            unit_bounds.estimate([0], [2], [3], budget)
    for xs in [([], [], []), ([1], [0], [2]), ([1], [1], [float("nan")])]:
        with pytest.raises(ValueError, match="interval"):
            unit_bounds.estimate(*xs)
