"""Exact examples and invariances of the turn count integral."""

import numpy as np
import pytest

from scripts.turn_distance.distance import by_event, discrepancy


def test_one_peak_and_missing():
    t = [0, 2, 3, 4, 10]
    a = [0, 3, 1, 1, 0]
    b = [0, 0, 0, 2, 0]
    assert discrepancy(t, a, b, 2) == pytest.approx((1 + 2 * 2 * 0.2) / 2)
    assert discrepancy(t, a, [0] * 5, 2) == pytest.approx(1.5)
    assert discrepancy(t, a, [0, -1, 0, 0, 0], 1) == pytest.approx(4)


def test_irregular_grid_ties_and_units():
    t = np.array([0, 1, 4, 8, 10, 15, 19])
    a = np.array([0, 3, 1, 1, 2, 2, 0])
    b = np.array([1, 2, 3, -1, 0, 1, 1])
    d = discrepancy(t, a, b, 3)
    assert d > 0
    assert discrepancy(2 * t + 5, 11 - 4 * b, -4 * a, 12) == pytest.approx(d)
    assert discrepancy(t, a, a + 7, 1) == 0
    assert discrepancy(t, a, np.zeros(7), 1) == pytest.approx(3 + 1 + 1)
    assert discrepancy(t, np.zeros(7), a * 1e-7, 1) == pytest.approx(5e-7)


def test_triangle():
    gen = np.random.default_rng(718)
    for _ in range(25):
        a, b, c = gen.normal(size=(3, 13))
        t = np.arange(13)
        assert (
            discrepancy(t, a, c, 1)
            <= discrepancy(t, a, b, 1) + discrepancy(t, b, c, 1) + 1e-12
        )


@pytest.mark.parametrize(
    "t,a,sd",
    [
        ([0, 1], [1], 1),
        ([0, 0], [1, 2], 1),
        ([0, 1], [1, 2], 0),
        ([0, 1], [float("nan"), 1], 1),
    ],
)
def test_bad_curves(t, a, sd):
    with pytest.raises(ValueError):
        discrepancy(t, a, t, sd)


def test_driver_excludes_pre_signal_activity():
    c = {"driver": {"events": {"e": {"onset": 2}}}, "scales": {"Y": 2}}
    r = {
        "trajectory_id": "e",
        "time": list(range(5)),
        "targets": {"Y": [0, 100, 0, 2, 0]},
    }
    assert by_event(c, [r], [{"Y": [0] * 5}]) == {"e": {"Y": 1}}
    with pytest.raises(ValueError):
        by_event(c, [], [])
