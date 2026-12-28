"""Numerical smoke test and content-addressed retry on a synthetic oscillator."""

import pytest

from scripts.flow_verifier import engine
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import invitations as inv
from scripts.verification_feedback import solver
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_verification_feedback_library import sample


def test_synthetic_solver_and_reuse(tmp_path):
    _, t, m = sample()
    m["result"]["theta"] = [0.2, 0.4, -0.5, 0.25, 0.2]
    ctx = engine.context(t, reading("path"), law() | {"target_sd": {"position": 0}})
    refits = inv.continuation(t, m)
    option = inv.slots(t, [], 0, refits)["new-00-0"]
    assert option["source"] == "exhausted"
    recipe = solver.recipe(option)
    assert recipe == solver.recipe(option | {"family": "other", "parent": "a"})
    result = solver.cached(
        tmp_path, "abc", lambda: solver.evaluate(t, ctx, recipe), verify=False
    )
    again = solver.cached(tmp_path, "abc", lambda: None, verify=True)
    assert again == result and result["assessment"]["grade"] == "supported"
    solver.check(result, recipe, "abc")
    assert solver.receipt(tmp_path, "abc", recipe) == result
    with pytest.raises(ValueError):
        solver.check(result, recipe | {"start": 7}, "abc")
    with pytest.raises(ValueError):
        solver.cached(tmp_path, "xyz", lambda: None, verify=True)
    assert result[ids.DIGEST]
