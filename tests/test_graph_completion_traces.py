"""Analytical checks for independent replay after all assignments have closed."""

import numpy as np
import pytest

from scripts.graph_completion import traces


def test_analytic_substitute_ramp_and_known_start():
    # Four columns of public roles give 15 features. Use the second input,
    # the product of the first two and a constant term for the second output.
    aliases = {"y2": "green", "u2": "den", "y1": "red", "u1": "main"}
    q = {
        "time": [3, 4, 6],
        "inputs": {"main": [1, 1, 1]},
        "auxiliaries": {},
        "initial": {"green": 4, "red": -3},
        "covariates": {"den": 2},
    }
    theta = np.zeros((60, 2))
    theta[15 + 2, 0] = 2
    theta[15 + 6, 0] = -1
    theta[15, 1] = 0.5
    fit = {
        "center": [0] * 4,
        "spread": [1, 1, 0, 0],
        "theta": theta.tolist(),
        "duration": 8,
        "sd": [1, 2],
        "root": [False, True],
    }
    curves = traces.filter_curve(aliases, fit, q)
    factor = 1 - np.exp(-np.array([0.0, 1.0, 3.0]))
    assert np.allclose(
        curves["red"], -3 + factor * np.tanh(2) * (2 - np.tanh(1)), rtol=1e-13
    )
    assert np.allclose(
        curves["green"], 2 * (np.sqrt(2) + factor * 0.5) ** 2, rtol=1e-13
    )
    assert curves["green"][0] == 4
    q["inputs"]["main"] = [0, 1, 1]
    step = traces.filter_curve(aliases, fit, q)
    assert step["red"][1] == pytest.approx(
        -3 + np.tanh(2) * (2 * factor[1] - np.exp(-1) * np.tanh(1))
    )
    with pytest.raises(ValueError, match="dimension"):
        traces.filter_curve(aliases, fit | {"theta": theta[:-1]}, q)
    with pytest.raises(ValueError, match="forcing"):
        traces.filter_curve(aliases, fit, q | {"targets": {}})
    with pytest.raises(ValueError, match="schedule"):
        traces.filter_curve(aliases, fit, q | {"time": [0, 0, 1]})
