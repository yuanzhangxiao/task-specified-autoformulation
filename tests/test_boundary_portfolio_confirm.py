"""Check actual trajectory displacement with a separate DOP853 implementation."""

import pytest

from scripts.boundary_portfolio import approve, choose, confirm, outcomes
from scripts.feedback_paths import integrate
from scripts.joint_admission import paired
from tests.test_boundary_portfolio_approve import service
from tests.test_boundary_portfolio_derive import prior
from tests.test_joint_admission_paired import example


def test_check_equations_and_initial_units():
    problem, point = prior()
    old = service(problem, point)
    new, _ = approve.attempt(problem, old)
    t = problem.data
    q = integrate.inputs(t.rows[0])
    cache = {}
    row = confirm.check(t, old, new, q, cache)
    assert 0 < row["terminal_movement_sd"] < row["all_time_bound_sd"]
    assert row["displacement_error_sd"] < 1e-9 and len(cache) == 2
    with pytest.raises(ValueError, match="Unreconciled"):
        confirm.check(
            t, old, new, q, cache, witness=(t.brief.keys["y1"], {"minimum": -200})
        )


def test_registration_disallows_missing_policy():
    good, _ = example(1.0)
    cases = {"one": {"s": {arm + ".s0": good for arm in choose.ARMS}}}
    scores = paired.aggregate(cases, {"s": "A"}, **outcomes.SPEC.pairing)
    assert scores["comparisons"]["terminal-pool"]["unchanged_curves"] == 4
    assert len(scores["comparisons"]) == 4
    del cases["one"]["s"]["pool.s0"]
    with pytest.raises(ValueError, match="Incomplete"):
        paired.aggregate(cases, {"s": "A"}, **outcomes.SPEC.pairing)
