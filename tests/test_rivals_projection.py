"""The restriction is on the response, not the signs of individual terms."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.competing_hypotheses import numerics, projection
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def test_feasible_minimum_at_intersection_and_unbounded_signal():
    a = np.array([[1.0, 0, 0], [0, 1.0, 0], [0.0, 0.0, 1.0]])
    sol = projection.correction(
        a, np.array([-4.0, 5.0, -1.0]), np.array([-2.0, 6.0, -np.inf]), 3
    )
    np.testing.assert_allclose(sol, [-2, 6, -1], atol=3e-9)
    assert projection.correction(a, sol, np.array([-2.0, 6.0, -np.inf]), 3) is sol


def test_singular_fit_and_no_feasible_solution():
    a = np.array([[1.0, 1.0], [2.0, 2.0]])
    sol = projection.correction(a, np.ones(2), np.array([3.0, -1.0]), 1)
    np.testing.assert_allclose(sol, [1.5, 1.5], atol=1e-8)
    proj = projection.Project()
    g = np.array([0.0])
    assert proj(np.array([[1.0], [-1.0]]), g, np.ones(2), 1) is g
    assert proj.counts == {"failed": 1}
    with pytest.raises(ValueError):
        projection.correction(a, np.ones(2), np.ones(2), 3)


def test_only_fitting_rows_constrain_a_shared_coefficient():
    t = list(examples())[8]
    f = replace(numerics.split(t, data(t), 0), project=projection.Project())
    z = np.ones(f.shape)
    # The fitting block favors a large positive gain despite a single sign reversal.
    f.observed["level"][:] = 5.0
    y = np.zeros_like(z)
    y[:, 1:] = 1.0
    y[f.fit, 1] = -1.0
    y[~f.fit, 1] = -20.0
    fit = numerics.linear(f, {"level": z}, {"gain": {"level": y}}, ())
    assert fit.coefficients["gain"] == pytest.approx(1.0, abs=2e-7)
    assert not fit.warnings(f, f.fit)
    assert fit.warnings(f, ~f.fit)
    np.testing.assert_array_equal(fit.values["level"], z + fit.coefficients["gain"] * y)
