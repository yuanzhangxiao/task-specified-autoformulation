"""Training-only tangent, accounting and rollback controls."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.research import fit_recovery_search as recovery
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.staged_fit_search import Search
from tests.test_fit_information import _example as hidden
from tests.test_staged_fitting import _example as staged


def test_equal_event_jacobian_with_hidden_initial_and_nonlinear_readout():
    source = hidden(equation="a*u + z - 0.1*y", feedback=True)
    c, s, rows = source.contract, source.spec, source.train
    c["target_domains"]["q"] = "positive"
    s["graph"]["variable_types"]["q"] = "algebraic"
    s["graph"]["sources"]["q"] = ["y", "z"]
    s["formula"]["parameters"].update(gain=2.0, offset=1.0)
    s["formula"]["equations"]["q"] = "gain*y + z**2 + offset"
    for row in rows:
        row["targets"]["q"] = [2, 3, 4]
    first = rows[0]
    first["time"].pop()
    first["inputs"]["u"].pop()
    for channel in first["targets"].values():
        channel.pop()
    engine = Search(c, s, rows, {"fixed": {"offset": 1.0}, "unused_inputs": []}, 0)
    engine.set_resolution(4)
    trials = recovery._Trials(engine, engine.start, 20)
    z = np.array([0.01, 0.05, -0.02])
    residual = trials.residual(z)
    tangent = trials.jacobian(z)
    values = engine.model.run(engine.records, trials.vector(z))
    expected = [
        np.mean(
            ((y - [row.targets[n] for n in engine.names]) / engine.scale[:, None]) ** 2
        )
        for (y, _), row in zip(values, engine.rows, strict=True)
    ]
    assert np.mean(residual**2) == pytest.approx(np.mean(expected))
    assert tangent[0, 2] != 0  # q(0) depends on shared z0.
    for j, delta in enumerate(np.eye(3) * 1e-5):
        numeric = (trials.residual(z + delta) - trials.residual(z - delta)) / 2e-5
        np.testing.assert_allclose(tangent[:, j], numeric, rtol=1e-7, atol=1e-8)


def test_recovery_reproducible_and_fixed_coordinates_are_unchanged():
    c, s, rows = staged()
    engine = Search(c, s, rows, analyze_support(c, s, rows), 1)
    origin = s["formula"]["parameters"]
    result = recovery.recover(engine, origin, budget=50)
    assert result == recovery.recover(engine, origin, budget=50)
    assert result["success"] and result["terminal_matches"]
    assert result["parameters"] == pytest.approx({"a": 1, "b": 2, "c": 0.4})
    assert result["terminal"] == result["parameters"]
    assert result["failures"] == 0 and 0 < result["jacobians"] < result["calls"] <= 50
    assert result["objective"] < 1e-12 < result["progress"]["initial_objective"]
    assert origin == {"a": 0.3, "b": 0.15, "c": 0.4}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("budget", "jacobians"), [(1, 0), (2, 1), (3, 1)])
def test_budget_charges_both_callbacks_and_preserves_progress(budget, jacobians):
    engine = hidden()
    origin = {"a": 1, "z0": 2}
    result = recovery.recover(engine, origin, budget=budget)
    assert result["calls"] == budget and result["jacobians"] == jacobians
    assert not result["success"] and not result["terminal_matches"]
    assert result["stop"] == "budget" and result["terminal"] is None
    assert result["objective"] <= result["progress"]["initial_objective"]
    if budget == 3:
        assert result["parameters"] != origin
    else:
        assert result["parameters"] == origin


def test_infeasible_optimum_does_not_overwrite_feasible_point():
    engine = hidden()
    for row in engine.train:
        row["targets"]["y"] = [1, -1, -3]
    engine = Search(
        engine.contract,
        engine.spec,
        engine.train,
        {"fixed": {}, "unused_inputs": []},
        0,
    )
    result = recovery.recover(engine, {"a": 1, "z0": 2}, budget=30)
    assert result["stop"] == "infeasible_terminal" and not result["success"]
    assert result["parameters"] is not None and not result["terminal_matches"]
    assert result["terminal"]["z0"] < 0
    values = engine.model.run(engine.records, engine.vector(result["parameters"]))
    assert engine._admissible(values)


def test_failed_tangent_retains_original_checkpoint(monkeypatch):
    engine = hidden()
    monkeypatch.setattr(recovery, "_tangent", lambda e: lambda x: np.array([np.nan]))
    origin = {"a": 1, "z0": 2}
    result = recovery.recover(engine, origin, budget=10)
    assert result["stop"] == "numerical_failure" and not result["success"]
    assert result["parameters"] == origin
    assert result["calls"] == 2 and result["jacobians"] == result["failures"] == 1


def test_rejected_last_trial_does_not_replace_accepted_terminal(monkeypatch):
    def optimizer(fun, initial, *, jac, **kwargs):
        fun(initial)
        jac(initial)
        fun(np.ones_like(initial))
        return SimpleNamespace(success=True, x=initial, message="xtol", optimality=1.0)

    monkeypatch.setattr(recovery, "least_squares", optimizer)
    result = recovery.recover(hidden(), {"a": 1, "z0": 2}, budget=4)
    assert result["terminal_matches"] and result["success"]
    assert result["calls"] == 3 and result["jacobians"] == 1


def test_fixed_engine_and_bad_requests():
    engine = hidden(fixed=("a", "z0"))
    origin = {"a": 1, "z0": 2}
    result = recovery.recover(engine, origin, budget=1)
    assert result["stop"] == "fixed" and result["terminal_matches"]
    assert result["calls"] == 1 and result["jacobians"] == 0
    for params in ({"z0": 2}, {"a": 1, "z0": 3}, {"a": np.nan, "z0": 2}):
        with pytest.raises(ValueError):
            recovery.recover(engine, params, budget=10)
    for limit in (True, 0, -1, 1.25):
        with pytest.raises(ValueError):
            recovery.recover(engine, origin, budget=limit)
