"""Exercise resolution propagation through fitting, replays and conditional checks."""

import numpy as np
import pytest

from autoformalism.research import adaptive_revision as adaptive
from autoformalism.research import discovery_checks as checks
from autoformalism.research import staged_fitted_direction as direction
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.revision_feasibility import Projected
from autoformalism.research.revision_search import ResponseObjective, Search
from tests.test_revision_feasibility import _example


@pytest.mark.parametrize("value", [True, 1, 0, 3, 4.0, 128])
def test_replay_grid_rejects_invalid_resolution(value):
    with pytest.raises(ValueError):
        solver.replay_grid(value)


def test_refinement_recompiles_flows_and_survives_independent_replay():
    initial = _example().engine
    rows = initial.train
    rows[1]["targets"]["d"] = [1, 8, 2]
    e = Search(
        initial.contract, initial.spec, rows, {"fixed": {}, "unused_inputs": []}, 100
    )
    obj = ResponseObjective(
        e, {"driver": "u", "target": "y", "pairs": schedule_pairs(rows, "u")}
    )
    x = e.start.copy()
    rate = Projected(obj).rate
    x = rate.change(x, 5.5)
    params = dict(zip(e.keys, x.tolist(), strict=True))
    old = e.records
    point = {"parameters": params}
    assert e.replay(point) is None
    assert "resolution_unverified" in point["replay_reasons"]
    e.set_resolution(8)
    model = Projected(obj)
    assert model.rate.maximum == 8
    assert e.records[0][0] is not old[0][0]
    assert model.records[0][0] is e.records[0][0]
    # Enforce the factual component floor, leaving the changed dynamics alone.
    model.residual(x)
    point = {"parameters": dict(zip(e.keys, x.tolist(), strict=True))}
    fit, report = e.replay(point)
    assert fit["rk4_substeps"] == 8
    assert report["features"]["grid_gap"] < 0.01
    assert "min_component_16" in report["features"]
    assert "min_component_8" in report["features"]
    assert checks.replay(e.spec, fit, e.train, "train", e.contract) == report
    effect = direction.meal_effects(
        e.spec | {"fit": fit | {"constrained_targets": e.names}},
        e.train,
        report["curves"],
        {"source": "u", "target": "y"},
    )
    assert effect["train_1"]["status"] == "scored"
    assert np.isfinite(effect["train_1"]["peak_delta"])


def test_only_qualified_binding_stops_trigger_a_finer_stage():
    shot = {
        "passed": True,
        "attempt": {"terminal_matches": True},
        "at_bound": adaptive.near_bound(3.999999, 4),
        "grid": [4, 8],
    }
    assert adaptive.disposition(shot, 8) == "refine"
    assert adaptive.disposition(shot, 4) == "resolution_limit"
    assert adaptive.disposition(shot | {"at_bound": False}, 8) == "interior"
    assert adaptive.disposition(shot | {"passed": False}, 8) == "unqualified"
    shot["attempt"]["terminal_matches"] = False
    assert adaptive.disposition(shot, 8) == "unsettled"
    with pytest.raises(ValueError):
        adaptive.near_bound(np.nan, 2)


def test_stage_rejects_skips_and_keeps_control_cap(monkeypatch):
    obj = _example()
    previous = {
        "bound": 2.0,
        "parameters": obj.engine.formula["parameters"],
    }
    with pytest.raises(ValueError, match="doubling"):
        adaptive.stage(obj, {}, previous, 8, 10, release=True)

    def solve(self, x, policy, limit):
        assert policy == "ratio" and limit == 10
        np.testing.assert_array_equal(x, obj.engine.start)
        return {"parameters": None, "stop": "budget", "calls": limit}

    monkeypatch.setattr(Projected, "solve", solve)
    for release, expected in [(True, 4.0), (False, 2.0)]:
        result = adaptive.stage(obj, {}, previous, 4, 10, release=release)
        assert result["bound"] == expected
        assert result["grid"] == [4, 8]
        assert adaptive.disposition(result, 32) == "unqualified"


def test_history_stops_at_interior_and_rejects_changed_parent(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from autoformalism.staged_topology import content_hash
    from scripts.assess_adaptive_revision import _history

    initial = {"parameters": {"x": 1.0}}
    name = "t-0-adaptive-4"
    child = {
        "grid": [4, 8],
        "passed": True,
        "attempt": {"terminal_matches": True},
        "at_bound": False,
    }
    saved = sealed_write(
        tmp_path / "runs" / f"{name}.json",
        {"upstream": content_hash(["source", name, initial]), "result": child},
    )
    manifest = {"plan": "source", "runs": {name: saved["artifact_sha256"]}}
    assert _history(tmp_path, manifest, "t", 0, initial, "adaptive") == [child]
    with pytest.raises(ValueError, match="Broken continuation"):
        _history(tmp_path, manifest, "t", 0, {}, "adaptive")


def test_metrics_follow_fitted_mesh_for_infusion_toggle(monkeypatch):
    from autoformalism.research import input_revision_metrics
    from tests.test_input_revision_metrics import _example as example

    visits = []
    original = solver._Rollout.__init__

    def record(self, graph, formula, names, steps):
        visits.append(steps)
        original(self, graph, formula, names, steps)

    monkeypatch.setattr(solver._Rollout, "__init__", record)
    result = input_revision_metrics.measure(*example(), substeps=8)
    assert result["resolved"] and result["adequate"]
    assert set(visits) == {8, 16}


def test_identified_rate_releases_at_four_then_stops_at_eight(monkeypatch):
    """An exact triangular-pulse response requires k=5 per minute, between caps."""
    initial = _example().engine
    rows = initial.train
    slope_correction = -np.expm1(-5.0) / 5
    rows[1]["targets"]["y"] = [
        0,
        1 - slope_correction,
        slope_correction * (1 - np.exp(-5.0)),
    ]
    for row in rows:
        row["targets"]["d"] = [2 + y for y in row["targets"]["y"]]
    contract = initial.contract | {
        "external_inputs": ["u"],
        "required_inputs": ["u"],
        "targets": ["y", "d"],
        "mode": "system",
        "directions": [{"kind": "causal_response", "source": "u", "target": "y"}],
    }
    # There is no scientific rubric on this synthetic first-order system.
    monkeypatch.setattr(
        checks, "structure", lambda *a: {"violations": [], "valid": True}
    )
    monkeypatch.setattr(
        checks, "audit_staged_directions", lambda *a: {"status": "pass"}
    )
    initial.spec["evidence"]["assignments"] = []
    initial.spec["revision"]["baseline"] = 0.0
    e = Search(contract, initial.spec, rows, {"fixed": {}, "unused_inputs": []}, 100)
    item = {"driver": "u", "target": "y", "pairs": schedule_pairs(rows, "u")}
    obj = ResponseObjective(e, item)
    start = {"bound": 2.0, "parameters": {"base": 0.5, "gain": 2.0, "r": np.log(6.0)}}
    first = adaptive.stage(obj, item, start, 4, 200, release=True)
    assert adaptive.disposition(first, 32) == "refine"
    second = adaptive.stage(obj, item, first, 8, 200, release=True)
    assert adaptive.disposition(second, 32) == "interior"
    assert second["rate"] == pytest.approx(5, rel=0.001)
    assert second["nmse"] < first["nmse"]


def test_rate_direction_probe_keeps_parameters_frozen():
    from scripts.check_revision_rate_support import probe

    obj = _example()
    x = obj.engine.formula["parameters"].copy()
    result = probe(obj, x, 4)
    assert result["fitted"]["target_max_change"] == 0
    assert result["rate_only"]["rate"] == pytest.approx(2 * result["fitted"]["rate"])
    assert result["rate_and_gains"]["rate"] == result["rate_only"]["rate"]
    assert x == obj.engine.formula["parameters"]
