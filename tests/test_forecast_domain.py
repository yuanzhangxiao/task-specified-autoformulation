"""Numerical guards for training-only intersample target checks."""

from copy import deepcopy

import pytest

from scripts import audit_joint_domain as audit
from scripts import forecast_domain as domain
from tests.test_audit_joint_domain import _example


def _case(initial=0.125, rule="nonnegative"):
    spec, rows, names, attempt = _example(initial)
    c = {"targets": names, "target_domains": {"y": rule}, "external_inputs": ["u"]}
    return (
        c,
        spec,
        {"parameters": attempt["parameters"]},
        [rows[0].model_dump(mode="json")],
    )


def test_detect_dip_without_passing_observations_after_initial(monkeypatch):
    pytest.importorskip("casadi")
    args = _case()
    before = deepcopy(args)
    replay = audit._replay

    def checked(model, row, params, grid):
        assert row.targets["y"] == (0.125, 0.125)
        return replay(model, row, params, grid)

    monkeypatch.setattr(audit, "_replay", checked)
    assert domain.check(*args) == [
        {
            "reason": "target_domain",
            "trajectory": "train_001",
            "target": "y",
            "domain": "nonnegative",
            "minimum": pytest.approx(-0.125),
            "time": 0.5,
        }
    ]
    assert args == before


def test_zero_distinguishes_positive_and_nonnegative():
    pytest.importorskip("casadi")
    # Use a fixed zero to avoid roundoff at the dip.
    c, spec, fit, train = _case(0)
    train[0]["inputs"]["u"] = [0, 0]
    assert domain.check(c, spec, fit, train) == []
    c["target_domains"]["y"] = "positive"
    assert domain.check(c, spec, fit, train)[0]["minimum"] == 0


@pytest.mark.parametrize("split", ["test", "val"])
def test_reject_other_splits_and_stale_bindings_before_simulation(split, monkeypatch):
    c, spec, fit, train = _case()

    def forbidden(*args):
        pytest.fail("Invalid replay reached simulation")

    monkeypatch.setattr(domain.solver, "_Rollout", forbidden)
    stale = fit | {"formula_sha256": "changed"}
    held = [train[0] | {"trajectory_id": split + "_001"}]
    for params, rows in [(fit, held), (stale, train), (fit, []), (fit, train * 2)]:
        assert (
            domain.check(c, spec, params, rows)[0]["reason"] == "domain_replay_failed"
        )


def test_failed_simulation_is_not_a_domain_pass(monkeypatch):
    pytest.importorskip("casadi")

    def failed(*args):
        raise ArithmeticError("nonfinite rollout")

    monkeypatch.setattr(audit, "_replay", failed)
    assert domain.check(*_case()) == [
        {"reason": "domain_replay_failed", "error": "ArithmeticError"}
    ]
