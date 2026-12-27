"""Recovery magnitude intervals share the uncertainty in the pre-step reference."""

from itertools import product

import numpy as np
import pytest

from scripts.independent_verifier.extent import extent, views


def test_bound_contains_every_corner_of_the_simultaneous_envelope():
    levels = np.array([-4.0, 1.0, -1.0])
    e = extent(levels, 0.2)
    assert e["fraction"] == 0.75
    for offsets in product([-0.2, 0.2], repeat=3):
        v = extent(levels + offsets, 0)
        assert e["lower"] <= v["fraction"] <= e["upper"]
    assert extent(np.zeros(3), 0)["fraction"] is None
    assert extent(levels, 4)["lower"] is None
    with pytest.raises(ValueError):
        extent(np.array([0.0, np.nan]), 0)
    with pytest.raises(ValueError):
        extent(levels, -1)


def test_pairing_and_reference_uncertainty_affect_estimated_size():
    data = np.array([[0.0, np.nan, 2.0, 10.0, 5.0], [0.0, np.nan, 2.0, 4.0, 4.0]])
    bounds = views(data, {"prefix": [0, 2], "held": [3, 4], "on": 0, "off": 1}, 0.2)
    assert bounds["absolute"]["fraction"] == pytest.approx(1 - 3 / 8)
    assert bounds["controlled"]["fraction"] == pytest.approx(1 - 1 / 6)
    assert bounds["controlled"]["lower"] == pytest.approx(1 - 1.4 / 5.6)
