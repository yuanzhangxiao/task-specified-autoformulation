"""Finite solver stops may fail conditional domains or coarse-grid agreement."""

import json

import pytest

from autoformalism.research import revision_stop_diagnostics as diag
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.revision_search import ResponseObjective, Search
from tests.test_revision_search import _case


def _fixture(monkeypatch, auxiliary=3.0, fast=False):
    original, item = _case()
    rows = original.train
    rows[1]["targets"]["d"][-1] = 2
    rows[1]["auxiliaries"]["b"][-1] = auxiliary
    spec = original.spec
    spec["evidence"]["assignments"] = []
    formula = spec["formula"]
    formula["equations"]["d"] = "2*base+y+2-b"
    if fast:
        formula["equations"]["y"] = "gain*u-5.5*y"
        spec["graph"]["sources"]["y"].append("y")
        for r in rows:
            r["targets"]["y"][0] = 1
    directions = [{"kind": "causal_response", "source": "u", "target": "y"}]
    contract = original.contract | {
        "external_inputs": ["u"],
        "targets": ["y", "d"],
        "mode": "system",
        "directions": directions,
    }
    engine = Search(contract, spec, rows, {"fixed": {}, "unused_inputs": []}, 100)
    # Keep real domain, replay and removal checks. This toy has no task rubric.
    monkeypatch.setattr(
        diag.checks, "structure", lambda *args: {"violations": [], "valid": True}
    )
    monkeypatch.setattr(
        diag.checks, "audit_staged_directions", lambda *args: {"status": "pass"}
    )
    return ResponseObjective(engine, item | {"pairs": schedule_pairs(rows, "u")})


def test_distinguish_counterfactual_domain_from_negative_response(monkeypatch):
    obj = _fixture(monkeypatch)
    point = {"parameters": {"base": 0.0, "gain": 4.0}}
    report = diag.diagnose(obj, point)
    json.dumps(report, allow_nan=False)
    assert point.keys() == {"parameters"}
    assert report["replay_reasons"] == []
    assert "unverified positive intervention effect" in report["training_reasons"]
    event = report["meal_failures"]["train_1"]
    assert event["reasons"] == ["domain"]
    assert event["peak_delta"] == pytest.approx(4)
    for steps in ("2", "4"):
        assert report["measured_minima"][steps]["d"] >= 0
        assert report["measured_component_minima"][steps]["d"] >= -1e-10
        assert event["minima"][steps]["d"] == pytest.approx(-1)
        assert event["component_minima"][steps]["d"] == pytest.approx(-4)


def test_counterfactual_offset_alone_is_not_a_domain_failure(monkeypatch):
    obj = _fixture(monkeypatch, auxiliary=1.5)
    report = diag.diagnose(obj, {"parameters": {"base": 0.0, "gain": 4.0}})
    assert report["meal_failures"] == {}
    assert "unverified positive intervention effect" not in report["training_reasons"]


def test_grid_failure_keeps_status_and_localizes_worst_sample(monkeypatch):
    obj = _fixture(monkeypatch, auxiliary=1.0, fast=True)
    report = diag.diagnose(obj, {"parameters": {"base": 1.0, "gain": 4.0}})
    assert report["replay_reasons"] == ["resolution_unverified"]
    assert report["training_reasons"] is None
    assert report["meal_failures"] == {}
    grid = report["grid"]
    worst = grid["2/4"]
    assert worst["maximum"] > 0.01 > grid["8/16"]["maximum"]
    assert worst["maximum"] > grid["4/8"]["maximum"] > grid["8/16"]["maximum"]
    assert worst["maximum"] == worst["by_target"][worst["target"]]["maximum"]
    assert worst["event"].startswith("train_") and worst["time"] > 0


@pytest.mark.parametrize("params", [{"gain": 3}, {"gain": 3, "base": float("nan")}])
def test_parameter_mismatch_rejected(monkeypatch, params):
    with pytest.raises(ValueError, match="complete finite"):
        diag.diagnose(_fixture(monkeypatch), {"parameters": params})
