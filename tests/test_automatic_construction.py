"""Boundary and resume checks for the four-task automatic construction study."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import discovery_checks as checks
from scripts import export_automatic_construction as deliver
from scripts import run_automatic_construction as run
from scripts import score_automatic_construction as score


def test_group_bound_handles_algebraic_targets_and_initializer_reachability():
    graph = {
        "sources": {"output": ["m"], "m": ["m", "x"]},
        "initializers": {"m": {"mode": "value", "scope": "shared_training"}},
    }
    rows = [
        {
            "time": [0, 1, 2],
            "targets": {"output": [v] * 3},
            "trajectory_id": f"train_{i}",
            "inputs": {"x": [0, 0, v]},
            "auxiliaries": {"other": [v] * 3},
            "covariates": {},
        }
        for i, v in enumerate([1, 2, 3])
    ]
    summary = checks._histories(graph, rows, {"output": 1})
    assert summary["post_initial_nmse_lower_bound"] == pytest.approx(1 / 3)
    assert summary["pointwise_conflict"]
    assert summary["largest_gaps"]["output"]["minimum_max_error"] == 1
    graph["initializers"]["m"] = {"mode": "map", "public_initials": ["other"]}
    assert (
        checks._histories(graph, rows, {"output": 1})["post_initial_nmse_lower_bound"]
        == 0
    )
    graph["initializers"]["m"] = {"mode": "value", "scope": "trajectory"}
    with pytest.raises(ValueError, match="Unsupported"):
        checks._histories(graph, rows, {"output": 1})


def test_error_uses_post_initial_equal_event_mean():
    records = [
        {
            "predicted": {"a": [1] * n, "b": [0] * n},
            "observed": {"a": [1000] + [v] * (n - 1), "b": [1] * n},
        }
        for v, n in ((1, 2), (5, 4))
    ]
    loss, individual = checks.error(records, {"a": 2.0, "b": 1.0})
    assert individual == {"a": 2, "b": 1}
    assert loss == 1.5


def test_automatic_resume_and_freeze_precede_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "TASKS", {"basin": run.TASKS["basin"]})
    monkeypatch.setattr(run, "LIMIT", 2)
    monkeypatch.setitem(run.BUDGET, "max_evaluations", 15)
    calls = []
    original = run.events

    def events(packet, split):
        calls.append(split)
        if split == "val":
            assert (tmp_path / "frozen.json").is_file()
        return original(packet, split)

    monkeypatch.setattr(run, "events", events)
    with pytest.raises(FileNotFoundError):
        score.score(tmp_path)
    assert not calls
    worker = run._fit

    def partial(args):
        if args[0].endswith("02"):
            raise RuntimeError("interrupted")
        return worker(args)

    monkeypatch.setattr(run, "_fit", partial)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run(tmp_path)
    checkpoint = tmp_path / "fits" / "basin-01.json"
    first = sealed_read(checkpoint)
    monkeypatch.setattr(run, "_fit", worker)
    frozen = run.run(tmp_path)
    assert frozen["fits"]["basin-01"] == first["artifact_sha256"]
    monkeypatch.setattr(
        run, "fit_formula", lambda *a, **kw: pytest.fail("repeated fit")
    )
    assert run.run(tmp_path) == frozen
    handoff = deliver.export(tmp_path)
    assert handoff == deliver.export(tmp_path)
    model = handoff["models"]["basin"]
    assert model["id"] == frozen["leaders"]["basin"]
    assert (
        model["fitted_formula"]["parameters"]
        == sealed_read(tmp_path / "fits" / f"{model['id']}.json")["fit"]["parameters"]
    )
    assert "val" not in calls
    before = score.score(tmp_path)
    assert before == score.score(tmp_path) and calls[-1] == "val"
    assert [r["id"] for r in before["rows"] if r["chosen"]] == [
        frozen["leaders"]["basin"]
    ]
    monkeypatch.setitem(run.BUDGET, "seed", 12)
    with pytest.raises(ValueError, match="changed"):
        score.score(tmp_path)
    assert calls[-1] == "train"
    monkeypatch.setitem(run.BUDGET, "seed", 100)
    checkpoint.write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        score.score(tmp_path)
    assert calls[-1] == "train"


def test_released_pathway_lost_and_foreign_splits():
    with pytest.raises(ValueError, match="Unknown split"):
        run.events(run.PUBLIC, "test")
    packet = run.PUBLIC / run.TASKS["t2-easy"]
    text = (packet / "proposer_prompt.txt").read_text()
    contract = run._contract(packet, text)
    with pytest.raises(ValueError, match="prompt"):
        run._contract(packet, "a different scientific task")
    spec = run.construct(contract, text, run.events(packet, "train"), 1)[0]
    edges = deepcopy(spec["graph"]["sources"])
    assert checks.structure(contract, spec, edges)["valid"]
    (binding,) = spec["evidence"]["assignments"]
    edges["U"].remove(binding["memory_states"][0])
    assert not checks.structure(contract, spec, edges)["valid"]
    edges = deepcopy(spec["graph"]["sources"])
    edges["U"].remove("Uii")
    assert not checks.structure(contract, spec, edges)["valid"]


def test_scoring_a_rejected_nominee_cannot_select_it():
    job = {
        "task": "basin",
        "spec": {"family": "control"},
        "preflight": {"reasons": ["no outlet"]},
    }
    result = score._assess("basin-99", job, {}, {}, None, [])
    assert result["status"] == "excluded_before_fit"
    assert not result["eligible"] and not result["matched"] and not result["chosen"]
    assert result["validation_nmse"] is None


def test_jacket_feed_cannot_count_as_two_distinct_thermal_roles():
    packet = run.PUBLIC / run.TASKS["cstr-hard"]
    contract = run._contract(packet, (packet / "proposer_prompt.txt").read_text())
    paths = checks._thermal_routes(contract, {"T": ["Cf", "Tjf", "T"]})
    assert paths["jacket"] == ["Tjf"]
    assert not paths["feed temperature"]
    assert checks._thermal_routes(contract, {"T": ["Cf", "Tjf", "Tf", "T"]})[
        "feed temperature"
    ] == ["Tf"]


def test_historical_overlays_must_agree_with_measured_scores_and_times():
    from scripts.audit_automatic_construction import paired

    curves = [
        {
            "trajectory_id": "val_001",
            "time": [0, 1],
            "observed": {"y": [1, 2]},
            "predicted": {"y": [1, 4]},
        }
    ]
    assert paired(curves, curves, {"y": 1}, 4)["recomputed_nmse"] == 4
    with pytest.raises(ValueError, match="score"):
        paired(curves, curves, {"y": 1}, 5)
    with pytest.raises(ValueError, match="Mismatched"):
        paired(curves, [curves[0] | {"time": [0, 2]}], {"y": 1}, 4)


def test_ignored_input_probe_distinguishes_changes_in_auxiliaries():
    from scripts.audit_automatic_construction import missing_interventions

    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["s"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {"equations": {"y": "s"}, "initializers": {}, "parameters": {}},
    }
    row = {
        "spec": spec,
        "features": {"training": {"external_inputs_by_target": {"y": []}}},
    }
    fit = {"scales": {"y": 1}, "parameters": {}}
    events = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1],
            "inputs": {"u": [0, i]},
            "targets": {"y": [0, i]},
            "auxiliaries": {"s": [0, 0.2 * i]},
            "covariates": {},
        }
        for i in range(2)
    ]
    (pair,) = missing_interventions(row, fit, events)
    assert pair["driver"] == "u" and pair["changed_auxiliaries"] == ["s"]
    assert pair["targets"]["y"] == pytest.approx(
        {"time": 1, "observed": 1, "predicted": 0.1}
    )
    events[-1]["targets"]["y"][0] = 1
    assert missing_interventions(row, fit, events) == []
