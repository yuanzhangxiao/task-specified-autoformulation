"""Tests for the general constrained refit, measured gates and frozen inputs."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.feature_refit import EVENT_FACTOR, FeatureSearch
from autoformalism.staged_topology import content_hash
from scripts.assess_feature_refit import decision
from scripts.recover_feature_refit import rescale
from scripts.run_feature_refit import probe, receipt
from tests.test_revision_feasibility import _example


def _problem(*, paired=False):
    obj = _example()
    e = obj.engine
    e.scales["d"] = e.scale[0] = 1.0
    params = {"r": 0.0, "base": 0.2, "gain": 1.0}
    values = e.model.run(e.records, e.vector(params))
    errors = (np.concatenate([v[0] for v in values], axis=1) - e.obs) / e.scale[:, None]
    events = {
        f"train_{i}": float(np.mean(errors[:, 3 * i + 1 : 3 * i + 3] ** 2))
        for i in range(2)
    }
    model = FeatureSearch(
        e,
        params,
        events,
        lambda a: a[1, -1:, :],
        np.array([-1.0, 0.0, -0.4]),
        np.array([1.0, 6.0, 0.4]),
        contrasts=[(obj.channel, a, b, j) for a, b, j, *_ in obj.pairs]
        if paired
        else [],
    )
    return model, params


def test_dynamics_readout_budget_and_protected_derivatives():
    model, _ = _problem(paired=True)
    origin = np.zeros(3)
    _, _, matrix = model.evaluate(origin, True)
    assert len(matrix) == 1 + 2 + 4 + 2
    np.testing.assert_allclose(matrix[1:3, 0], 1 - 1 / EVENT_FACTOR, atol=1e-9)
    for j, step in enumerate(1e-5 * np.eye(3)):
        diff = (model.evaluate(step)[2][:, 0] - model.evaluate(-step)[2][:, 0]) / 2e-5
        np.testing.assert_allclose(matrix[:, 1 + j], diff, atol=1e-7)
    assert matrix[-1, 0] < 0
    assert model.names == ["base", "gain", "r"]
    # A negative baseline breaches the recorded algebraic floor.
    assert model.evaluate(np.array([-0.2, 0, 0]))[2][3, 0] < 0


def test_repair_stops_at_event_ceiling():
    model, params = _problem()
    model.fn = lambda a: a[1, -1:, :] - a[1, -2:-1, :]
    old = model.evaluate(np.zeros(3))[2][0, 0]
    shot = model.solve(params)
    assert shot["success"] and shot["feature_mse"] < old
    z = model.encode(model.e.vector(shot["parameters"]))
    _, f, m = model.evaluate(z)
    assert m[1:, 0].min() >= -1e-8 and m[2, 0] == pytest.approx(0, abs=1e-6)
    assert abs(f[0, 0]) > 0.01
    limited = model.solve(params, limit=1)
    assert not limited["success"] and limited["feature_mse"] <= old + 1e-8
    with pytest.raises(ValueError, match="limit"):
        model.solve(params, limit=0)


def test_replay_and_reconditioning_preserve_physical_box():
    model, _ = _problem()
    result = probe(model)
    assert result["rank"] == 3
    assert result["tradeoffs"]["feature_only"]["forward"]
    lo, hi = model.decode(model.lo), model.decode(model.hi)
    with pytest.raises(ValueError, match="sensitivities"):
        rescale(model, result | {"unreliable": ["gain"]})
    rescale(model, result)
    np.testing.assert_allclose(model.decode(model.lo), lo, atol=1e-12)
    np.testing.assert_allclose(model.decode(model.hi), hi, atol=1e-12)


def test_invalid_features_and_budget_keys():
    model, p = _problem()
    e = model.e
    with pytest.raises(ValueError, match="baseline"):
        FeatureSearch(
            e, p, {}, model.fn, model.decode(model.lo), model.decode(model.hi)
        )
    model.fn = lambda a: a[0, 0]
    with pytest.raises(ValueError, match="layout"):
        model.evaluate(np.zeros(3))


def test_resume_refuses_other_identity(tmp_path):
    name = "case"
    row = {"terminal": 1}
    manifest = {"plan": "abc", "runs": {name: content_hash(row)}}
    sealed_write(
        tmp_path / "runs" / "case.json",
        {"upstream": content_hash(["abc", name]), "result": row},
    )
    assert receipt(tmp_path, manifest, name) == row
    with pytest.raises(ValueError, match="Different"):
        receipt(tmp_path, manifest | {"plan": "other"}, name)


def test_tradeoff_requires_two_real_stops_and_actual_cost():
    timing = {
        "groups": {"group": {"events": ["large"]}},
        "events": {"large": {"error_minutes": -21}},
    }
    prior = {"feedback": {"early_doses": ["group"]}, "branches": [{"timing": timing}]}
    b = {
        "attempt": {"stop": "ok", "terminal_matches": True},
        "regressions": [],
        "passed": True,
        "timing": {"large": -18},
        "corrected": False,
    }
    report = {
        "paired_stop": True,
        "supported": False,
        "branches": {"first": b, "second": b},
    }
    cost = b | {"regressions": ["small"], "timing": {"large": -5}}
    side = {"0.1": {"branches": {"slow": cost}}}
    screen = {"rank": 2, "unreliable": []}
    assert decision(prior, report, side, screen)["status"] == "tradeoff"
    assert decision(prior, report, {}, screen)["status"] == "inconclusive"
    assert (
        decision(prior, report | {"paired_stop": False}, side, screen)["status"]
        == "inconclusive"
    )
    b["attempt"]["stop"] = "solver_limit"
    assert decision(prior, report, side, screen)["status"] == "inconclusive"


def test_joint_refit_includes_initial_map_on_non_relaxation_equations():
    from autoformalism.research.staged_fit_search import Search
    from tests.test_trajectory_function_fitting import problem

    graph, formula, train, _ = problem()
    formula["initializers"]["y"] = "theta*state0_x"
    formula["parameters"]["theta"] = 0.8
    e = Search(
        {"target_domains": {"output": "positive"}},
        {"graph": graph, "formula": formula, "evidence": {}},
        train,
        {"fixed": {}, "unused_inputs": []},
        19,
    )
    old = (
        np.concatenate([y for y, _ in e.model.run(e.records, e.start)], axis=1) - e.obs
    ) / e.scale[:, None]
    events = {
        r.trajectory_id: float(np.mean(old[:, i * 6 + 1 : i * 6 + 6] ** 2))
        for i, r in enumerate(e.rows)
    }
    model = FeatureSearch(
        e,
        formula["parameters"],
        events,
        lambda a: a[0, [0, 5, 6, 11], :],
        np.zeros(2),
        np.ones(2) * 3,
    )
    assert model.screen()["rank"] == 2
    result = model.solve(formula["parameters"])
    assert result["success"]
    assert result["parameters"] == pytest.approx({"k": 1.5, "theta": 1.0}, abs=2e-4)


def test_numerical_floor_only_for_zero_nonnegative_domains():
    from scripts.recover_feature_refit import _roundoff

    model, _ = _problem()
    before = np.stack(model.floors)
    _roundoff(model)
    after = np.stack(model.floors)
    np.testing.assert_array_equal(after[before > 0], before[before > 0])
    np.testing.assert_array_equal(after[before == 0], -1e-11)


def test_nested_square_preserves_external_gain_and_rejects_unknown_edits():
    from autoformalism.expressions.parser import RestrictedParser
    from scripts.probe_feature_candidate import GAIN, insert_square

    expr = "exp(r)/3*(max(0,1+2*(a+b*((x-3)/4)))-y)+g*u"
    params = {"a": 0, "b": 1, "r": -0.2, "g": 1}
    edit = insert_square(expr, "y", "x", params)
    assert edit.endswith("+ g * u")
    assert f"(b + {GAIN} * ((x - 3) / 4)) * ((x - 3) / 4)" in edit
    parse = RestrictedParser().parse
    assert parse(edit, location="y").symbols == parse(expr, location="y").symbols | {
        GAIN
    }
    with pytest.raises(ValueError, match="collision"):
        insert_square(edit, "y", "x", params)
    for bad in ("max(0,b*x+b*x)", "b*x", "max(0,sin(b*x))", "max(0,b*(x**2))"):
        with pytest.raises(ValueError, match="exactly one"):
            insert_square(bad, "y", "x", params)
