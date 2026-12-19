"""Independent checks of Gaussian integration bounds and the fast-memory case."""

from itertools import product

import numpy as np
import pytest

from scripts.continuous_search_control import _boxes, experiment, log_ratios
from scripts.diagnosis_controls import DESIGNS
from scripts.mechanism_controls import LENGTH, SIGMA, TIME, _means
from scripts.specification_contrast import whiten


def test_box_vertices_and_malformed_data():
    y = np.array([[0.5, -1.0], [1.8, 0.1]])
    c = np.array([[2.0, 2.0], [0.1, 0.9]])
    r = np.array([[0.2, 0.3], [0.01, 0.03]])
    lo, hi = log_ratios(y, c, r)
    for location in product([-1, 0, 1], repeat=2):
        x = c + r * location
        ll = ((y * y).sum(1)[:, None] - ((y[:, None] - x) ** 2).sum(2)) / 2
        assert (lo <= ll).all() and (ll <= hi).all()
    with pytest.raises(ValueError, match="radii"):
        log_ratios(y, c, -r)


def test_boxes_enclose_independent_exact_solutions_including_tail():
    times = TIME[(TIME != 1) & (TIME != 4)]
    rates = np.array([0.5, 3.0, 64.0])
    c, r = _boxes(times, rates)
    for k in (0.5, 1.0, 3.0, 60.0, 100.0, 1e20):
        i = np.searchsorted(rates, k, side="right") - 1
        parts = []
        for h in DESIGNS["AB"]:
            x, d = _means(np.array([[0.0, 1.0, k, 0.0], [1.0, 0.0, 0.0, 0.0]]), h)
            diff = (x - d)[np.isin(TIME, times)]
            parts.append(whiten(times, diff[:, None], SIGMA, LENGTH).ravel())
        assert np.all(np.abs(np.hstack(parts) - c[i]) <= r[i])


def test_refinement_can_only_narrow_the_interval():
    for x, y in zip(experiment(4, 8), experiment(4, 32), strict=True):
        a, b = x["median_interval"]
        c, d = y["median_interval"]
        assert a - 1e-9 <= c <= d <= b + 1e-9
        assert y["max_width"] <= x["max_width"] + 1e-9
    with pytest.raises(ValueError):
        experiment(1, -1)


def test_measured_switches_distinguish_models_on_the_fixed_control():
    rows = experiment(25, 64)
    for row in rows:
        assert row["excluded_memory"] == 0
        assert row["excluded_direct"] == (25 if row["design"] == "complete" else 0)
    assert rows[-1]["review"] > rows[-4]["review"]
