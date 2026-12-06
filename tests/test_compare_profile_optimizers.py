"""Matched budgets, finite-difference correctness and non-smooth profile failures."""

import numpy as np
import pytest

from scripts import compare_profile_optimizers as compare
from tests.test_continuous_range_profile import system


def test_gradient_matches_known_profile_and_charges_perturbations():
    grid, outcomes, loss = system()
    pairs = grid["pairs"]
    design = compare.pilot.rate_design(grid, outcomes, 8)
    start = design["start_indices"][0]

    def evaluate(rates):
        return {"fit_nmse": loss(rates), "eligible": True}

    for method in compare.METHODS:
        run = compare.optimize_start(method, pairs, design, start, evaluate)
        trace = run["trace"]
        assert trace[0]["rates"] == pairs[start]
        assert 1 <= len(trace) <= 8
        if method == "gradient":
            first = run["gradients"][0]
            delta = np.array(first["log_rates"]) - np.log([1.15, 1.22])
            expected = 2 * delta / (1 + delta @ delta) ** 2
            np.testing.assert_allclose(first["gradient"], expected, atol=2e-4)
            half = compare.check_initial_gradient(run, evaluate)
            assert [r["axis"] for r in half] == [0, 1]
            np.testing.assert_allclose(
                [r["half_step_slope"] for r in half], expected, atol=2e-4
            )
            assert [r["role"] for r in trace[:3]] == [
                "objective",
                "difference",
                "difference",
            ]
        else:
            assert not run["gradients"]
            assert all(r["role"] == "objective" for r in trace)
            assert not compare.check_initial_gradient(run, evaluate)


def test_no_derivative_across_infeasible_probes():
    grid, outcomes, _ = system()
    design = compare.pilot.rate_design(grid, outcomes, 8)
    start = design["start_indices"][0]

    def evaluate(rates):
        return {"fit_nmse": 0.1 if rates == grid["pairs"][start] else None}

    run = compare.optimize_start("gradient", grid["pairs"], design, start, evaluate)
    assert run["stop"] == "no_verified_difference"
    assert not run["gradients"]
    assert len(run["trace"]) <= design["max_requests_per_start"]
    with pytest.raises(ValueError, match="Unknown"):
        compare.optimize_start("typo", grid["pairs"], design, start, evaluate)
