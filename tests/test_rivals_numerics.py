"""One-sided response access, exact flow and regression coupling."""

import itertools
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.competing_hypotheses import numerics as n
from tests.test_pathway_public import fixture


def test_filters_against_independent_integration():
    t = np.array([0.0, 0.1, 0.3, 0.6, 0.73, 1.0])
    x = np.array([[0.0, 1.0, 4.0, -3.0, 0.0, 2.0]])
    result = []
    y0 = np.zeros(3)
    for a, b in itertools.pairwise(t):

        def field(u, y):
            return [np.interp(u, t, x[0]) - 2 * y[0], y[0] - 9 * y[1], y[1]]

        sol = solve_ivp(field, (a, b), y0, rtol=1.0e-12, atol=1.0e-14)
        y0 = sol.y[:, -1]
        result.append(y0)
    first = n.response(t, x, 2)
    second = n.cascade(first, n.response(t, x, 9), 2, 9)
    zero = n.response(t, x, 0)
    third = n.cascade(
        n.cascade(zero, first, 0, 2), n.cascade(zero, n.response(t, x, 9), 0, 9), 2, 9
    )
    np.testing.assert_allclose(
        np.vstack((first, second, third))[:, 1:], np.array(result).T, atol=2e-12, rtol=0
    )
    with pytest.raises(ValueError):
        n.cascade(first, second, 1, 1)


def test_no_access_to_omitted_outcomes_and_joint_gains():
    case = fixture()
    rows = deepcopy(case.rows)
    rows[1]["targets"]["a"] = [1] + [float("nan")] * 3
    rows[3]["targets"]["b"] = [4]
    f = n.split(case.task, rows, 0)
    x = f.lag("@constant", 0)
    y = n.linear(
        f,
        {k: v + 0 * x for k, v in f.starts.items()},
        {"c": {"a": x, "b": 2 * x}, "blank": {"d": x * 0}},
        (),
    )
    y.check(f)
    assert y.rank == 1 and y.coefficients["blank"] == 0
    assert y.fit_score(f) > 0
    np.testing.assert_allclose(
        y.values["b"] - f.starts["b"], 2 * (y.values["a"] - f.starts["a"])
    )
    rows[0]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="training"):
        n.split(case.task, rows, 0)


def test_nonfinite_fitting_data_is_rejected():
    case = fixture()
    case.rows[0]["targets"]["d"][2] = float("inf")
    with pytest.raises(ValueError):
        n.split(case.task, case.rows, 0)
