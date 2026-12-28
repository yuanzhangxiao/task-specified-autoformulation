"""Independent enumeration of weak levels and all bounded position choices."""

import json
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.model_discovery import order_bound


def exhaustive(lo, hi, y):
    """Integer intervals with up to three samples have this exact test grid.

    At most three distinct locations must fit strictly between adjacent endpoints.
    For each order, fit *all* common readings on a half-unit grid in sensor units.
    """
    grid = [range(4 * a, 4 * b + 1) for a, b in zip(lo, hi, strict=True)]
    readings = np.array(list(product(range(2 * min(y), 2 * max(y) + 1), repeat=len(y))))
    loss = np.max(abs(readings - 2 * np.array(y)), axis=1)
    good = np.zeros(len(loss), bool)
    for x in product(*grid):
        valid = np.ones(len(loss), bool)
        for i, j in product(range(len(y)), repeat=2):
            if x[i] <= x[j]:
                valid &= readings[:, i] <= readings[:, j]
        good |= valid
    return min(loss[good]) / 2


def test_three_point_grids_and_random_interval_constraints():
    rng = np.random.default_rng(472)
    for _ in range(96):
        a = rng.integers(-1, 2, 3)
        b = a + rng.integers(0, 2, 3)
        y = rng.integers(-2, 3, 3)
        answers = order_bound.radius(a, b, y)
        for direction, values in (("increasing", y), ("decreasing", -y)):
            r = answers["directions"][direction]
            assert r["error"] == exhaustive(a, b, values)
            if r["pair"]:
                first, second = r["pair"]
                assert first["high"] <= second["low"]
                assert (
                    abs(first["observation"] - second["observation"]) == 2 * r["error"]
                )


def test_machine_spread_and_exact_ties():
    x = np.ones(5)
    y = np.array([0, 1, 2, 3, 4])
    tight = order_bound.radius(x, x, y)
    assert tight["error"] == 2 and tight["exact_link_excluded"]
    assert tight["fraction_of_range"] == 0.5
    assert order_bound.sensitivity(x, x, y)["relaxed"]["error"] == 0
    a = order_bound.sensitivity(y, y + 1.0e-12, [0, 3, 1, 2, 4])
    assert a["fixed"]["error"] == a["relaxed"]["error"] == 1.0
    assert a["relaxed"]["orientations"] == ["increasing"]
    assert order_bound.radius([0], [1], [4.0])["status"] == "constant_sensor"
    low = order_bound.radius([0, 1], [1, 2], [1, 0])["directions"]["increasing"]
    assert low["error"] == 0.5
    tiny = order_bound.radius([0, 1], [1, 2], [np.nextafter(0.0, 1.0), 0.0])
    assert Fraction(tiny["directions"]["increasing"]["exact_error"]) > 0
    with pytest.raises(ValueError, match="closed"):
        order_bound.radius([0, 2], [1, 1], [-2, 1])
    with pytest.raises(ValueError, match="closed"):
        order_bound.radius([], [], [])
    with pytest.raises(ValueError, match="Mismatched"):
        order_bound.sensitivity(x, x[:-1], y)


def test_positive_exact_violation_cannot_be_reported_as_zero():
    # Both polarities must assign the same reading at duplicate coordinates.
    tiny = float(np.nextafter(0.0, 1.0))
    result = order_bound.radius([1, 1], [1, 1], [tiny, 0])
    assert result["exact_link_excluded"]
    for entry in [result, *result["directions"].values()]:
        assert entry["error"] is None
        assert Fraction(entry["exact_error"]) == Fraction(tiny) / 2
        assert entry["fraction_of_range"] == 0.5
    small = order_bound.radius([0, 1, 2], [0, 1, 2], [tiny, 0, 1e308])
    assert small["fraction_of_range"] is None
    assert Fraction(small["exact_fraction_of_range"]) > 0
    assert small["directions"]["decreasing"]["error"] == 5e307
    json.dumps([result, small], allow_nan=False)


def test_finite_intervals_wider_than_a_float_have_no_float_width():
    with np.errstate(over="raise"):
        result = order_bound.sensitivity([4e307, 1], [-4e307, 1], [2, 1])
    assert result["largest_width"] is None
    assert result["width_status"] == "outside_float_range"
    assert result["relaxed"]["status"] == "informative"
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="finite"):
        order_bound.sensitivity([1e308], [-1e308], [0])
    with pytest.raises(ValueError, match="finite"):
        order_bound.sensitivity([float("inf")], [0], [0])
