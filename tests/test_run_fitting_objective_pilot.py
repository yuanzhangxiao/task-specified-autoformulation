"""Fit only disjoint training cohorts and replay authenticated results."""

from copy import deepcopy

import pytest

from scripts import run_fitting_objective_pilot as pilot


def _rows(n):
    return [
        {
            "trajectory_id": f"train_{i:03d}",
            "targets": {"T": [2, 3, 4, 5]},
            "time": [0, 1, 2, 3],
            "inputs": {},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(n)
    ]


def test_partition_and_calibration(monkeypatch):
    rows = _rows(16)

    def build(name, fitting):
        return {"sum": sum(r["targets"]["T"][-1] for r in fitting)}

    def load(task, split):
        assert split == "train"
        return rows

    monkeypatch.setattr(pilot.reference, "events", load)
    monkeypatch.setattr(pilot.equations, "TASKS", {"t2-fixed": pilot.equations.T2})
    monkeypatch.setattr(pilot.equations, "build", build)
    before = pilot._setup()[0]["folds"]
    rows[15]["targets"]["T"][-1] = 100
    after = pilot._setup()[0]["folds"]
    key = "t2-fixed-C"
    assert "train_015" in before[key]["omitted"]
    assert before[key] == after[key]
    assert before["t2-fixed-A"] != after["t2-fixed-A"]
    with pytest.raises(ValueError, match="complete partition"):
        pilot.partition(pilot.equations.T2, rows[:-1])


def test_resume_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot.equations, "TASKS", {"linear": "linear"})
    rows = _rows(4)

    def build(_, fitting):
        assert len(fitting) in (3, 4)
        return {
            "graph": {
                "initializers": {"T": {"mode": "observed_initial", "channel": "T"}},
                "variable_types": {"T": "differential"},
                "sources": {"T": []},
            },
            "formula": {
                "parameters": {"a": 0.5},
                "equations": {"T": "a"},
                "initializers": {},
            },
        }

    monkeypatch.setattr(pilot.reference, "events", lambda *a: deepcopy(rows))
    monkeypatch.setattr(pilot.equations, "build", build)
    monkeypatch.setattr(pilot, "_policies", lambda name: ["pooled"])
    monkeypatch.setattr(pilot, "LIMITS", (2, 50))
    evaluate = pilot.metrics.evaluate

    def check(*args):
        assert (tmp_path / "frozen.json").exists()
        return evaluate(*args)

    monkeypatch.setattr(pilot.metrics, "evaluate", check)
    first = pilot.run(tmp_path)
    assert first["results"]["linear-pooled-50"]["all"]["nmse"] < 1e-12
    assert first["results"]["linear-pooled-2"]["exhausted"] == 8
    monkeypatch.setattr(pilot.solver, "fit", lambda *a, **kw: pytest.fail("refit"))
    assert first == pilot.run(tmp_path)
    path = next((tmp_path / "fits").glob("*.json"))
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        pilot.run(tmp_path)


def test_infusion_diagnostic_requires_exact_training_replay(monkeypatch):
    spec = {"formula": {"parameters": {"iv": 0.5}}}
    train = _rows(2)
    held = _rows(3)[-1:]

    def replay(spec, rows, parameters, scales):
        value = parameters["iv"] if len(rows) == 1 else 0
        return {"status": "scored", "curves": value}

    monkeypatch.setattr(pilot.solver, "replay", replay)
    monkeypatch.setattr(pilot.metrics, "evaluate", lambda pred, *args: {"value": pred})
    result = pilot._replay_infusion(spec, {}, {"iv": 30}, train, held)
    assert result["metrics"]["value"] == 0.5
    assert result["returned"] == 30
    with pytest.raises(ValueError, match="changes the fitting replay"):
        pilot._replay_infusion(spec, {}, {"iv": 30}, train[:1], held)
