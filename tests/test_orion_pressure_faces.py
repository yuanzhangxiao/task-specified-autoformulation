"""Exact two-coordinate tests of inward amplification."""

import numpy as np
import pytest

from scripts.orion_pressure_faces import inward


@pytest.mark.parametrize(
    ("signs", "expected"),
    [([1, 1], 1.0), ([-1, -1], 1.0), ([1, -1], np.sqrt(2.0)), ([0, 0], np.sqrt(2.0))],
)
def test_orthant(signs, expected):
    j = np.eye(2) * np.sqrt(2.0)
    g, vector = inward([j], np.array([[1.0, -1.0]]), np.array(signs))
    assert g == pytest.approx(expected)
    assert np.all(np.array(signs) * vector >= 0)
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_active_failures():
    with pytest.raises(ValueError, match="rank"):
        inward([np.ones((2, 2))], np.ones((1, 2)), np.zeros(2))
    with pytest.raises(ValueError, match="Too many"):
        inward([np.eye(8)], np.ones((1, 8)), np.ones(8))
    with pytest.raises(ValueError, match="directions"):
        inward([np.eye(2)], np.ones((1, 2)), np.array([0.0, 7.0]))
