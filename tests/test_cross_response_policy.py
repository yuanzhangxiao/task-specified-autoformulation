"""Test the decision policy without any published benchmark inputs."""

from copy import deepcopy

import pytest

from scripts.cross_response import audit, measure, policy
from tests.test_orion_crossfit import _fixture


def table():
    m, rows = _fixture(second=True)
    ref, curves = audit.baseline(m, rows)
    p = measure.priorities(ref)[0]
    plan = {"order": {"coefficients": [None] * 4}}
    return m, rows, ref, curves, p, plan


def test_missing_sign_followed_by_full_replay():
    inputs = table()
    entry = policy.slot(*inputs, "coefficients", 0)
    assert entry["local"]["evaluations"] <= policy.LIMIT
    projected, local = entry["records"]
    assert projected["audit"]["eligible"]
    assert projected["audit"]["nmse"] == 0
    assert local["audit"]["eligible"]
    assert policy.choose([entry])["selected"] == projected["id"]
    continuation = policy.slot(*inputs, "coefficients", 2, reuse=entry)
    assert continuation["local_start"] == projected["model"]["artifact_sha256"]
    assert continuation["profile"]["status"] == "shared"
    with pytest.raises(ValueError, match="reuse"):
        policy.slot(*inputs, "coefficients", 2, reuse=entry | {"nested": "other"})


def test_failed_solver_tie_and_no_promotion():
    inputs = table()

    def fail(*_, **kw):
        raise ArithmeticError("infeasible point")

    t = policy.slot(*inputs, "coefficients", 0, solve=fail)
    assert t["local"]["status"] == "failed"
    q = t["records"][0]
    assert q["audit"]["eligible"]
    v = deepcopy(q)
    v["complexity"][0] += 1
    v.update(id="response/1/local", arm="response")
    mock = [{"records": [v, q]}]
    assert policy.choose(mock)["selected"] == q["id"]
    q["audit"]["eligible"] = False
    winners = policy.choose(mock)
    assert winners["selected"] == v["id"]
    result = {"slots": mock, "winners": winners}
    assert policy.candidate(result) == v
    assert policy.candidate(result, "coefficients") is None
    result["winners"]["selected"] = q["id"]
    with pytest.raises(ValueError, match="Unqualified"):
        policy.candidate(result)
    v["audit"]["eligible"] = False
    assert policy.choose(mock)["selected"] is None


def test_no_bypassing_optimizer_budget_or_spec():
    def excess(*_, **kw):
        return {"status": "unresolved", "evaluations": kw["max_evaluations"] + 1}

    with pytest.raises(ValueError, match="receipt"):
        policy.slot(*table(), "coefficients", 0, solve=excess)

    def changed(m, *_, **kw):
        return {"model": m | {"spec": {}}, "status": "fitted", "evaluations": 1}

    with pytest.raises(ValueError, match="changed"):
        policy.slot(*table(), "coefficients", 0, solve=changed)


def test_no_optimizer_on_pass_or_validation(tmp_path):
    m, rows, ref, curves, p, plan = table()
    t = policy.slot(m, rows, ref, curves, p, plan, "coefficients", 0)
    fit = t["records"][0]["model"]

    def forbidden(*args, **kwargs):
        pytest.fail("no clean reversal")

    summary = policy.experiment(tmp_path, "a", fit, rows, solve=forbidden)
    assert summary["decision"] == "no_clean_reversal"
    assert policy.experiment(tmp_path, "a", fit, rows, solve=forbidden) == summary
    with pytest.raises(ValueError, match="Checkpoint plan"):
        policy.experiment(tmp_path, "b", fit, rows, solve=forbidden)
    with pytest.raises(ValueError, match="train"):
        policy.fit(
            tmp_path, "Example", [rows[0] | {"trajectory_id": "val_5"}, *rows[1:]]
        )
