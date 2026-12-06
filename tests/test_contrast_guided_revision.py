"""Fitting-only branching, intervention isolation and independent eligibility replay."""

import numpy as np
import pytest

from scripts import run_contrast_guided_revision as run
from tests.test_scalar_input_correction import synthetic_reversal


def test_equal_rate_budget_and_branching_use_only_fitting_admission():
    policy = {"families": {"a": {}, "b": {}}, "followup": {"id": "union"}}
    rates = np.geomspace(0.001, 100, 18).tolist()
    shared = run.allocate(policy, rates, 36)
    assert len(shared) == len(set(shared)) == 12
    assert shared[0] == rates[0] and shared[-1] == rates[-1]
    assert set(shared) <= set(rates)
    assert run.allocate(policy | {"followup": None}, rates, 36) == rates
    assert run.allocate({"families": {}, "followup": None}, rates, 36) == []
    rejected = {"a/00": {"eligible": False}, "b/00": {"eligible": False}}
    assert run.next_action(rejected, policy["followup"]) == "fit_union"
    assert run.next_action(rejected, None) == "stop_exhausted"
    accepted = rejected | {"b/01": {"eligible": True}}
    assert (
        run.next_action(accepted, policy["followup"]) == "stop_with_fitting_admission"
    )
    with pytest.raises(ValueError):
        run.allocate(policy, rates, 2)
    with pytest.raises(ValueError):
        run.allocate(policy, [1, 1, 2], 36)


def test_independent_term_and_mixed_product_have_distinct_event_support():
    terms = [
        {"inputs": ["a", "b"], "centers": [0, 0]},
        {"inputs": ["b"], "centers": [0]},
    ]
    cases = {
        "mixed": ([1, 0], [0, 1]),
        "solo": ([0, 0], [0, 1]),
        "held": ([1, 0], [0, 0]),
    }
    rows = [
        {"id": k, "supplied": dict(zip(["a", "b"], xs, strict=True))}
        for k, xs in cases.items()
    ]
    curves = {k: np.array([1.0, 2.0]) for k in cases}
    effects = run.event_effects(rows, terms, curves, curves)
    assert effects["mixed"]["active"] == [["a", "b"], ["b"]]
    assert effects["solo"]["active"] == [["b"]]
    assert effects["held"]["active"] == []
    with pytest.raises(ValueError, match="Protected scalar"):
        run.event_effects(rows, terms, curves, curves | {"held": np.array([1, 2.1])})


def test_eligible_multiterm_fit_checked_against_its_original_scalar_and_audits():
    scalar, problem, bounds = synthetic_reversal()
    events = [
        {
            "id": k,
            "time": e.time,
            "targets": {"y": e.target},
            "supplied": dict(zip(problem.model["names"], e.signals.T, strict=True)),
        }
        for k, e in problem.events.items()
    ]
    parent_panel, reference = run.measure(scalar, events, "y", problem.scale)
    parent = {"model": scalar, "fitting": parent_panel}
    terms = [
        {"inputs": ["u", "v"], "centers": [1, 2]},
        {"inputs": ["v"], "centers": [2]},
    ]
    limits = {"endpoints": [], "ranges": [], "contrast_bounds": bounds}
    fitted = run.solver.fit_cell(problem, 0.8, terms, **limits)
    args = (problem, events, terms, limits, parent, reference)
    receipt, row = run.assess(fitted, *args)
    assert receipt["eligible"] and not receipt["lost"]
    assert row["fitting"]["mean_nmse"] < 1e-13
    assert receipt["event_effects"]["train_2"]["max_change"] < 1e-11
    with pytest.raises(ValueError, match="replay"):
        run.assess(fitted | {"train_nmse": 1.0}, *args)
    receipt, row = run.assess({"status": "conditional_lp_infeasible"}, *args)
    assert not receipt["eligible"] and row is None
