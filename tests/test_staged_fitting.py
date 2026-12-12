"""Numerical, decision and training-isolation tests for the fitting interface."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import staged_fitting as fitting
from autoformalism.research.staged_fit_search import Search, weights
from autoformalism.research.trajectory_function_fitting import _rows
from scripts import export_construction_folds as export
from scripts import run_automatic_construction as construction
from scripts import run_staged_fitting as pilot


def _example():
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["d", "u", "v"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "a*d + b*u + c*v"},
            "parameters": {"a": 0.3, "b": 0.15, "c": 0.4},
            "initializers": {},
        },
        "evidence": {},
    }
    contract = {
        "targets": ["y"],
        "mode": "scalar",
        "external_inputs": ["d", "u", "v"],
        "auxiliaries": [],
        "requirements": [],
        "required_paths": [],
        "target_domains": {"y": "nonnegative"},
        "initialization_mode": "common_hidden_preparation",
        "descriptions": {"d": "concentration", "u": "feed temperature", "v": "jacket"},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3],
            "inputs": {"d": [1, 2, 1, 1], "u": [0, i == 2, 0, 0], "v": [0, 0, 0, 0]},
            "auxiliaries": {},
            "covariates": {},
            "targets": {"y": [3, 4.5 + (i == 2), 6 + 2 * (i == 2), 7 + 2 * (i == 2)]},
        }
        for i in range(3)
    ]
    for row in rows:
        row["inputs"]["u"] = list(map(int, row["inputs"]["u"]))
    return contract, spec, rows


def test_rare_event_and_point_weights_are_bounded_and_preserve_mass():
    _, _, rows = _example()
    parsed = _rows(rows, "train")
    points = [{"target": "y", "index": 2, "trajectory_id": "train_0"}]
    w = weights(parsed, ["y"], ["train_2"], points).reshape(3, 4) ** 2
    np.testing.assert_allclose(w.sum(axis=1), [2, 2, 8])
    np.testing.assert_allclose(w[0], [0.4, 0.4, 0.8, 0.4])
    assert w.sum() == pytest.approx(12)


def test_identification_screen_and_fixed_coordinate():
    contract, spec, rows = _example()
    saved = deepcopy(spec)
    result = fitting.fit_candidate(contract, spec, rows, calls_per_start=100)
    assert result["support"]["fixed"] == {"c": 0.4}
    assert result["support"]["rare_events"] == ["train_2"]
    assert result["information"]["concentrated"]["b"]["fraction"] == pytest.approx(1)
    assert result["information"]["sensitivity"]["rank"] == 2
    assert result["decision"]["action"] == "insufficient_excitation"
    assert result["decision"]["selected"] is None
    assert spec == saved
    for arm in result["arms"].values():
        assert arm["calls"] <= 200
        assert arm["fit"]["parameters"] == pytest.approx({"a": 1, "b": 2, "c": 0.4})
        assert all(x["parameters"]["c"] == 0.4 for x in arm["attempts"])


def test_no_optimizer_before_missing_path_decision(monkeypatch):
    contract, spec, rows = _example()
    contract["external_inputs"].append("missing")
    contract["required_inputs"] = ["missing"]
    for row in rows:
        row["inputs"]["missing"] = [0, 0, 1, 1]
    monkeypatch.setattr(Search, "search", lambda *a: pytest.fail("unexpected fit"))
    result = fitting.fit_candidate(contract, spec, rows)
    assert result["arms"] == {}
    assert result["decision"]["action"] == "repair_path"
    with pytest.raises(ValueError, match="at least two"):
        fitting.fit_candidate(contract, spec, rows, calls_per_start=1)
    with pytest.raises(ValueError, match="train trajectory"):
        fitting.fit_candidate(contract, spec, [rows[0] | {"trajectory_id": "val_000"}])


def test_revision_requires_persistent_errors_and_settled_fits():
    points = [
        {
            "trajectory_id": f"train_{i}",
            "target": "x",
            "kind": "peak",
            "index": 2,
            "error": -1,
        }
        for i in range(2)
    ]
    support = {"missing_inputs": [], "missing": [], "inputs": {}}
    arm = {
        "eligible": True,
        "attempts": [{"training_nmse": 0.02, "stop": "gtol", "terminal_matches": True}]
        * 2,
        "repeated": points,
        "remaining": points,
        "rare_nmse": None,
        "point_mse": 1.0,
        "audit": {"nmse": 0.02, "per_target": {"x": 0.02}},
    }
    arms = {"pooled": arm, "adaptive": deepcopy(arm) | {"point_mse": 0.5}}
    result = fitting._decision(support, arms)
    assert result["action"] == "review_equations" and result["selected"] == "adaptive"
    arms["pooled"]["remaining"] = points[:1]
    assert fitting._decision(support, arms)["action"] == "retain"
    arms["pooled"]["remaining"] = points
    arms["adaptive"]["attempts"][0]["stop"] = "budget"
    assert fitting._decision(support, arms)["action"] == "check_numerical_reliability"
    arms["adaptive"]["audit"]["per_target"]["x"] = 0.04
    assert fitting._decision(support, arms)["selected"] == "pooled"
    arms["pooled"]["eligible"] = arms["adaptive"]["eligible"] = False
    assert fitting._decision(support, arms)["selected"] is None


def test_panel_freeze_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(construction, "TASKS", {"basin": construction.TASKS["basin"]})
    monkeypatch.setattr(construction, "LIMIT", 1)
    monkeypatch.setitem(pilot.SETTINGS, "calls_per_start", 20)
    source = tmp_path / "panels"
    root = tmp_path / "fits"
    read = construction.events

    def train(packet, split):
        assert split == "train"
        return read(packet, split)

    monkeypatch.setattr(construction, "events", train)
    export.build(source)
    forecast = pilot._predict

    def check(*args):
        assert (root / "frozen.json").exists()
        return forecast(*args)

    monkeypatch.setattr(pilot, "_predict", check)
    first = pilot.run(root, source)
    assert first["results"]["basin-0"]["candidates"] == {}
    assert len(first["results"]["basin-1"]["candidates"]) == 1
    monkeypatch.setattr(pilot, "fit_candidate", lambda *a, **k: pytest.fail("refit"))
    assert first == pilot.run(root, source)
    next((root / "fits").glob("*.json")).write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        pilot.run(root, source)


def test_solver_stop_at_invalid_terminal_does_not_qualify_incumbent(monkeypatch):
    from types import SimpleNamespace

    from autoformalism.research import staged_fit_search as search

    c, spec, rows = _example()
    engine = Search(c, spec, rows, {"unused_inputs": [], "fixed": {}}, 0)

    def solve(fun, start, **kw):
        fun(start)
        invalid = start.copy()
        invalid[0] = -10
        fun(invalid)
        return SimpleNamespace(x=invalid, success=True, message="gtol")

    monkeypatch.setattr(search, "least_squares", solve)
    attempt = engine.search(engine.start, 1, 10)
    assert attempt["terminal"]["replay_reasons"] == ["y domain"]
    assert not attempt["terminal_matches"]
    assert engine.replay(attempt)
    assert not fitting._settled({"attempts": [attempt, attempt]})


def test_ablation_only_changes_one_fitting_input():
    from scripts.audit_staged_rare_inputs import remove_driver

    contract, spec, rows = _example()
    saved = deepcopy(rows)
    fit = {"parameters": {"a": 1.0, "b": 2.0, "c": 0.4}, "scales": {"y": 1.0}}
    report = remove_driver(contract, spec, fit, rows[-1], "u")
    assert report["status"] == "conditional_model_response"
    assert report["delta"]["y"] == pytest.approx([0, 1, 2, 2])
    assert saved == rows
    assert (
        remove_driver(contract, spec, fit, rows[0], "u")["status"]
        == "no_zero_start_pulse"
    )
    with pytest.raises(ValueError, match="train trajectory"):
        remove_driver(
            contract, spec, fit, rows[-1] | {"trajectory_id": "test_011"}, "u"
        )
