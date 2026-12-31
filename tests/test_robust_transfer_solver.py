"""The warm control has the original cap, active-edge checks and no holdout."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.function_revision import optimize
from scripts.protected_functions import diagnosis
from scripts.robust_transfer import solver, surgery
from tests.test_protected_functions_routes import matched_problem
from tests.test_robust_transfer_models import observed, one


def test_same_work_unit_reuses_variational_solver_and_rejects_tampering(tmp_path):
    p, _, parent = matched_problem()
    t = p.data
    seed = surgery.Seed.parent(parent)
    r = solver.run(t, seed)
    assert r == {
        k: v
        for k, v in optimize.run(t.brief, t.data, seed.model, seed.theta, None).items()
        if k not in ("addition", "result")
    }
    fit = solver.Search(p, tmp_path, "registration", False)
    direct, _ = surgery.direct(
        p, seed, diagnosis.audit(t, seed.model, parent["result"]["loss"])
    )
    first, init = fit.trial("direct", direct, parent, [])
    assert (
        init.theta != direct.theta
        and first["admissible"]
        and first["ablation"][0]["passed"]
    )
    assert first["result"]["loss"] < 1e-7
    assert first["work"]["calls"] <= 108 and first["work"]["audits"] <= 2
    assert replace(fit, verify=True).trial("direct", direct, parent, [])[0] == first
    modified = deepcopy(r)
    modified["audits"][0]["loss"] += 1
    with pytest.raises(ValueError, match="replay"):
        solver._check(t, seed, modified)
    with pytest.raises(ValueError, match="budget"):
        solver._check(t, seed, r | {"work": r["work"] | {"calls": 109}})


def test_no_latent_uses_same_optimizer_and_two_grid_certification():
    t = one().data
    s = surgery.Seed(observed(), [0.1, 0.1], None)
    out = solver.run(t, s)
    solver._check(t, s, out)
    assert out["audits"] and out["audits"][0]["mesh_max"] < 1e-2


def test_smaller_tie_not_a_license_to_lose_support_or_underperform():
    def point(n, err, ok=True):
        return {
            "model": {"flows": [{}] * n, "hidden": []},
            "addition": None,
            "admissible": ok,
            "result": {"theta": [0.1] * n, "loss": err},
        }

    parent = point(3, 1.0)
    tied = point(2, 0.908)
    best = point(3, 0.9)
    assert solver.choose(parent, [tied, best, point(1, 0.5, False)]) == tied
    assert solver.choose(parent, [point(1, 0.91), best]) == best
    assert (
        solver.guard(parent, point(2, 0.98), link=True, reduced=True)
        == "insufficient_link_gain"
    )
    assert (
        solver.guard(parent, point(1, 1.011), link=False, reduced=True)
        == "not_a_near_tie"
    )
    assert solver.guard(parent, point(2, 1.009), link=False, reduced=True) is None
    assert (
        solver.guard(parent, parent, link=False, reduced=False)
        == "insufficient_reduction"
    )


def test_binding_or_worst_event_regression_cannot_be_bought_with_loss():
    _, _, p = matched_problem()
    new = deepcopy(p)
    new["result"]["loss"] = 0
    new["result"]["per_event"][0] = 1000
    new["review"]["checks"][1]["status"] = "conflict"
    assert {"binding_regression", "worst_event_regression"} <= set(
        solver.violations(p, new)
    )
