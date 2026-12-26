"""The screen must be conservative even under ties and collinearity."""

from itertools import product

import numpy as np
import pytest

from scripts.efficient_assessment.envelope import bounds


def test_all_subsets_multiple_offsets_and_single_exclusions():
    rng = np.random.default_rng(21651)
    masks = np.array(list(product([False, True], repeat=5)))
    offsets = np.arange(len(masks)) % 4
    for _ in range(12):
        x = rng.normal(size=(114, 5)) * np.exp(rng.normal(size=5))
        y = rng.normal(size=(114, 4))
        f = bounds(x, y, masks, offsets)
        assert not f.fallback and f.solves == 1
        for floor, m, i in zip(f.rss, masks, offsets, strict=True):
            a, b = x[:, m], y[:, i]
            rss = np.sum((b - a @ np.linalg.lstsq(a, b, rcond=None)[0]) ** 2)
            assert 0 <= floor <= rss + 1e-12
            if m.sum() >= 4:
                assert floor == pytest.approx(rss, rel=1e-8)


def test_exclusion_penalties_cannot_be_added():
    x = np.array([[1.0, -0.99], [0.0, 0.01], [0.1, -0.1]])
    y = x @ np.ones((2, 1))
    f = bounds(x, y, np.zeros((1, 2), bool), np.array([0]))
    assert not f.fallback and 0 < f.rss[0] <= np.sum(y * y)


def test_duplicate_and_zero_columns_do_not_hide_access_to_a_term():
    x = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    y = np.array([[2.0], [1.0]])
    f = bounds(
        x,
        y,
        np.array([[False, True, False], [True, False, False], [False, False, True]]),
        np.zeros(3, int),
    )
    assert not f.fallback
    np.testing.assert_allclose(f.rss, [1.0, 1.0, 5.0])
    e = bounds(x[:, 2:], y, np.zeros((1, 1), bool), np.zeros(1, int))
    assert e.solves == 0 and e.rss[0] == pytest.approx(5.0)


def test_numerical_failure_gives_no_grounds_to_exclude():
    for x in (
        np.ones((4, 1)) * [1.0, 2.0],
        np.ones((4, 2)) * 1e-140,
        np.ones((4, 2)) * 1e168,
    ):
        f = bounds(x, np.ones((4, 1)), np.ones((2, 2), bool), np.zeros(2, int))
        assert f.fallback and not np.any(f.rss)
    with pytest.raises(ValueError):
        bounds(np.eye(2), np.eye(2), np.ones((1, 2), bool), np.array([-1]))
