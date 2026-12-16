"""Exact arithmetic for the training event-space diagnostic."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from autoformalism.research.event_span import (
    basis,
    contrasts,
    direction,
    squared_distance,
)


def test_primitive_binary_direction_preserves_small_distinctions():
    assert direction(iter([0.0, -0.5, 0.25])) == (0, 2, -1)
    assert direction([0.0, -0.0]) == (0, 0)
    # The tiny intervention can be multiplied by an arbitrarily large gain.
    near = direction([1.0, np.nextafter(1.0, 2.0)])
    assert near == (2**52, 2**52 + 1)
    assert basis([(1, 1), near]) == ((1, 0), (0, 1))
    assert squared_distance(((1, 1), near), np.eye(2)) == 0
    small = np.nextafter(0.0, 1.0)
    assert direction([small, 1]) == (1, 2**1074)
    assert squared_distance((), np.array([[small]])) == Fraction(1, 2**2148)


def test_canonical_echelon_and_primitive_contrasts():
    rows = [(0, 3, -2, 0), (0, 0, 0, 0), (2, 0, 1, 1), (-4, -6, 2, -2)]
    expected = ((2, 0, 1, 1), (0, 3, -2, 0))
    for order in permutations(rows):
        assert basis(order) == expected
        assert contrasts(order, 4) == ((-3, 4, 6, 0), (-1, 0, 0, 2))
    assert contrasts((), 2) == ((1, 0), (0, 1))
    assert contrasts(((1, 0), (0, 1)), 2) == ()
    assert contrasts(((1, 1, 1), (0, 1, -1)), 3) == ((-2, 1, 1),)


def test_shared_event_does_not_count_twice_and_amplitudes_are_preserved():
    # The two difference-to-baseline contrasts overlap. The optimal common
    # reading is the event mean at each time, here exactly 1/6 and 2/3.
    y = np.array([[0.5, 0], [0, 2], [0, 0]])
    score = squared_distance(((1, 1, 1),), y)
    assert type(score) is Fraction
    assert score == Fraction(17, 6)
    assert squared_distance((), y) == Fraction(17, 4)
    assert squared_distance(((1, 1, 1),), y + 1e12) == score
    assert squared_distance(((1, 1, 1),), y[::-1]) == score


def test_equivalence_to_orthogonal_projection_on_well_conditioned_inputs():
    rng = np.random.default_rng(7462)
    for n in range(2, 10):
        raw = rng.integers(-5, 6, size=(n - 1, n))
        allowed = basis(raw)
        assert len(contrasts(allowed, n)) + len(allowed) == n
        y = rng.normal(size=(n, 5))
        prediction = raw.T @ np.linalg.lstsq(raw.T, y, rcond=None)[0]
        assert float(squared_distance(allowed, y)) == pytest.approx(
            np.sum((y - prediction) ** 2), abs=1e-12
        )
        assert squared_distance(allowed, raw.T) == 0


def test_invalid_inputs_and_bounded_work():
    with pytest.raises(ValueError):
        basis([(1,), (1, 2)])
    with pytest.raises(ValueError):
        direction([np.nan])
    with pytest.raises(ValueError):
        contrasts(((1, 2),), 3)
    with pytest.raises(ValueError):
        squared_distance(((1,),), np.array([[np.inf]]))
    with pytest.raises(ValueError):
        squared_distance((), np.zeros(4))
    with pytest.raises(OverflowError):
        direction([1.0] * 33)
    with pytest.raises(OverflowError):
        basis([(1 << 8192, 1)])
    with pytest.raises(OverflowError):
        basis((1,) for _ in range(16_385))
    with pytest.raises(OverflowError):
        squared_distance((), np.zeros((2, 140_000)))
