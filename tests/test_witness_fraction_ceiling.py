"""Test the continuous signed-fraction relaxation at registered fitting rates."""

from fractions import Fraction as Q

import numpy as np
import pytest
from scipy.optimize import minimize

from autoformalism.research.witness_fraction_ceiling import fraction_ceiling


@pytest.mark.parametrize("budget,truth", [(0, 1), (2, 2), (18, 4)])
def test_both_fractions_bind_on_a_circle(budget, truth):
    # max min(-x1,x2) on the circle centered at (-1,1).
    r = fraction_ceiling(np.eye(2), [-1, 1], [0, 1], budget, relative_slack=0)
    assert r["status"] == "certified_upper"
    assert r["relaxed_optimum_lower"] <= truth <= r["upper_fraction"]
    assert r["upper_fraction"] - r["relaxed_optimum_lower"] < 1e-12


def test_rank_one_collinear_opposing_fractions_and_no_feasible_model():
    rows = [[1, 2], [1, 2], [0, 0]]
    r = fraction_ceiling(rows, [-1, 1, 0], [0, 1], 4)
    assert r["upper_fraction"] == 0 and r["design_rank"] == 1
    impossible = fraction_ceiling(rows, [-1, 1, 0], [0, 1], 1)
    assert impossible["status"] == "contrast_exceeds_nmse_for_every_fraction"
    assert impossible["contrast_minimum_sse"] == 2
    zero = fraction_ceiling([[0], [0]], [-2, 3], [0, 1], 14)
    assert zero["upper_fraction"] == 0 and zero["design_rank"] == 0


def test_float_slack_and_exact_tiny_signal_and_extremal_weight():
    # The first row always attains twice the second fraction. Only the second binds.
    r = fraction_ceiling(
        [[-2e-100], [1e-100]], [-1, 1], [0, 1], 2, relative_slack=Q(1, 4)
    )
    # (1 - 2b)^2 + (1-b)^2 <= 2, hence maximum b = 6/5.
    assert r["relaxed_optimum_lower"] <= 1.6 <= r["upper_fraction"]
    assert r["upper_fraction"] == pytest.approx(1.6)
    assert Q(r["mixing_weight"]) < Q(1, 10**12)


def test_random_full_rank_matches_independent_constrained_optimizer():
    rng = np.random.default_rng(9132)
    for _ in range(8):
        x = rng.normal(size=(15, 2))
        y = x @ rng.normal(size=2) + rng.normal(size=len(x))
        extrema = [int(np.argmin(y)), int(np.argmax(y))]
        budget = float(1.1 * y @ y)
        rows = x[extrema] / y[extrema, None]
        opt = minimize(
            lambda v: -v[-1],
            np.zeros(3),
            jac=lambda v: np.array([0.0, 0.0, -1.0]),
            method="SLSQP",
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda v, b=budget, y=y, x=x: b
                    - np.sum((y - x @ v[:-1]) ** 2),
                },
                {"type": "ineq", "fun": lambda v, rows=rows: rows @ v[:-1] - v[-1]},
            ],
            options={"ftol": 1e-11, "maxiter": 500},
        )
        assert opt.success
        r = fraction_ceiling(x, y, extrema, budget, relative_slack=0)
        assert r["upper_fraction"] == pytest.approx(opt.x[-1], abs=5e-7)
        assert r["upper_fraction"] - r["relaxed_optimum_lower"] < 1e-10


def test_unavailable_or_misidentified_extrema():
    assert (
        fraction_ceiling([[1], [2]], [0, 1], [0, 1], 3)["status"]
        == "no_observed_reversal"
    )
    with pytest.raises(ValueError, match="Extrema"):
        fraction_ceiling([[1], [2]], [-1, 1], [1, 0], 3)
