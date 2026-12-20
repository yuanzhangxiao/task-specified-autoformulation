"""No dependence on graph labels or on nominal gains at zero drive."""

import casadi as ca
import numpy as np
import pytest

from scripts.orion_feedback.data import Event
from scripts.orion_reentry import clock
from scripts.orion_restricted import invariance


@pytest.mark.parametrize("family", ["v3", "v4"])
def test_symbolic_subspace_all_states(family):
    rng = np.random.default_rng(86)
    box = np.array(list(clock.bounds(family).values()))
    p = np.mean(box, axis=1)
    p[-1] = 0.0
    mask = invariance.design(family, {"input_origin": 0.0, "input": 1.0})
    candidates = mask["free"]
    q = p.copy()
    q[candidates] = rng.uniform(*box[candidates].T)
    assert invariance.check_mask(mask, p, q, "edit") == len(candidates)
    for _ in range(5):
        z = [0.0, *rng.uniform(-0.5, 0.5, 3)]
        assert clock.field(z, 0.0, p, family) == clock.field(z, 0.0, q, family)
    t = np.array([0.0, 0.02, 0.12, 0.13, 0.4, 1.0, 1.1, 2.0])
    data = [Event(t, np.ones_like(t), np.array([i])) for i in (-1.0, 0.0, 2.0)]
    assert invariance.replay(data, family, p) == invariance.replay(data, family, q)
    assert clock.field(z, 1.0, p, family) != clock.field(z, 1.0, q, family)
    with pytest.raises(ValueError, match="protected"):
        invariance.check_mask(mask, p, q, "refit")
    q[mask["frozen"][0]] += 1e-10
    with pytest.raises(ValueError, match="protected"):
        invariance.check_mask(mask, p, q, "edit")
    with pytest.raises(ValueError, match="centering"):
        invariance.design(family, {"input_origin": 1e-15, "input": 1.0})


def test_dependence_through_initials_and_interactions():
    p = ca.SX.sym("p", 5)
    x = ca.SX.sym("x")
    start = ca.vertcat(0, p[1], 0, x)
    rhs = [ca.SX(0), p[0] * p[4] * x, p[3] * x, ca.SX(0)]
    assert invariance.dependencies(rhs, start, p) == [0, 1, 3, 4]
    for change in (True, False):
        with pytest.raises(ValueError, match="invariant"):
            if change:
                invariance.dependencies([x, *rhs[1:]], start, p)
            else:
                invariance.dependencies(rhs, ca.vertcat(x, start[1:]), p)


def test_unforced_forecast_must_match():
    from scripts.orion_restricted.panel import check_issued

    plans = {"fold": {"models": {"original": {"scales": {}}, "edit": {"scales": {}}}}}
    requests = {"fold": {"a": {"inputs": {"channel": [0.0, 0.0]}}}}
    forecasts = {
        "original": {"predicted": {"channel": [0.0, 0.01]}},
        "edit": {"predicted": {"channel": [0.0, 0.01]}},
    }
    records = {"records": {"fold": {"a": {"values": forecasts}}}}
    assert check_issued(plans, requests, records)["fold"]["a"]["identical"] == [
        "edit",
        "original",
    ]
    forecasts["edit"]["predicted"]["channel"][-1] += 0.0001
    with pytest.raises(ValueError, match="drift"):
        check_issued(plans, requests, records)
    requests["fold"]["a"]["inputs"]["channel"][0] = 0.001
    assert check_issued(plans, requests, records)["fold"] == {}


@pytest.mark.parametrize("family", ["v3", "v4"])
def test_nested_active_sets_and_full_nuisance_check(family, monkeypatch):
    from scripts.orion_restricted import solver

    names = clock.bounds(family)
    point = np.mean(list(names.values()), axis=1)
    t = np.linspace(0.0, 2.0, 51)
    data = [Event(t, np.sin(t), np.sin(t)), Event(t, np.ones_like(t), np.cos(t))]
    mask = invariance.design(family, {"input_origin": 0.0, "input": 1.0})
    judge = solver.Restricted(data, family, None)
    zero = invariance.replay(data, family, point)
    calls = []

    def record(sim, start, indexes):
        calls.append(indexes)
        return {"point": point.tolist()}

    monkeypatch.setattr(solver.review, "optimize", record)
    monkeypatch.setattr(judge, "assess", lambda p: {})
    monkeypatch.setattr(judge, "certify", lambda p: {"count": len(judge.free)})
    for arm in ("original", "refit", "edit"):
        q = judge.solve(point, mask, arm, zero)
        assert q["resting"] == zero and q["audit"]["count"] == len(names) - 1
    assert calls == [mask["free"][:-1], mask["free"]]


def test_nonzero_command_origin_abstains_before_any_refit(tmp_path, monkeypatch):
    from scripts.orion_probe.fixture import PROMPT
    from scripts.orion_restricted import solver

    events = [
        {
            "inputs": {
                "control": [0.2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
            },
            "targets": {
                "reading": [
                    0.0,
                    1.0,
                    0.0,
                    -1.0,
                    0.0,
                    1.0,
                    0.0,
                    -1.0,
                    0.0,
                    1.0,
                    0.0,
                    -1.0,
                ]
            },
            "time": list(range(12)),
            "auxiliaries": {},
            "covariates": {},
            "trajectory_id": f"train_{i:03d}",
        }
        for i in range(3)
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("Parent fit should not start")

    monkeypatch.setattr(solver.model, "_parents", forbidden)
    decision = solver.fit(PROMPT, events, checkpoint=tmp_path)
    assert "centering" in decision["abstain"]
    assert solver.verify(PROMPT, events, checkpoint=tmp_path) == decision
    assert solver.fit(PROMPT, events, checkpoint=tmp_path) == decision
    events[-1]["targets"]["reading"][-1] += 0.01
    with pytest.raises(ValueError, match="plan"):
        solver.verify(PROMPT, events, checkpoint=tmp_path)
