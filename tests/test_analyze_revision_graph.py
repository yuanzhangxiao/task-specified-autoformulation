"""Check support certificates independently of the fitting criterion."""

from itertools import product

import pytest

from autoformalism.staged_topology import content_hash
from scripts import analyze_revision_graph as audit
from tests.test_describe_revision_paths import _bind, _model
from tests.test_response_rehearsal import _example


def test_all_three_by_three_graphs_have_matching_lower_and_upper_witnesses():
    for bits in product((0, 1), repeat=9):
        edges = [[k for j, k in enumerate("abc") if bits[3 * i + j]] for i in range(3)]
        result = audit.certificate(edges)
        matched = result["matched_row_by_parameter"]
        assert all(k in edges[i] for k, i in matched.items())
        assert len(set(matched.values())) == len(matched) == result["rank_upper_bound"]
        witness = set(result["witness_rows"])
        neighbors = {k for i in witness for k in edges[i]}
        assert neighbors == set(result["witness_parameters"])
        assert 3 - len(matched) == len(witness) - len(neighbors) == result["deficit"]
    assert audit.certificate([])["deficit"] == 0


def test_zero_gain_shared_parameter_and_initial_map_propagation():
    model = _model()
    model["fit"]["parameters"]["slope"] = 0.0
    _bind(model)
    assert "meter" not in model["fit"]["effective_sources"]["display"]
    targets = audit.reach(model["spec"], model["fit"])
    assert targets["decay"] == ["alarm", "display", "meter"]
    assert targets["common"] == targets["decay"]
    assert targets["coupling"] == ["display"]
    graph, form = model["spec"]["graph"], model["spec"]["formula"]
    graph["initializers"]["alarm"] = {
        "mode": "map",
        "public_initials": [],
        "state_initials": ["relay"],
    }
    form["initializers"] = {"relay": "root", "alarm": "state0_relay"}
    form["parameters"]["root"] = 0.2
    model["fit"]["parameters"]["root"] = 0.2
    _bind(model)
    targets = audit.reach(model["spec"], model["fit"])
    assert targets["root"] == ["alarm", "display"]
    # Only the initial dependency propagates to alarm.
    assert targets["coupling"] == ["display"]
    graph["sources"]["meter"].append("display")
    form["equations"]["meter"] += " + display"
    _bind(model)
    assert audit.reach(model["spec"], model["fit"])["coupling"] == targets["decay"]
    model["fit"]["graph_sha256"] = "bad"
    with pytest.raises(ValueError, match="Unverified"):
        audit.reach(model["spec"], model["fit"])


def test_selected_rows_only_and_optimistic_bound_stricter_than_counting():
    model = _model() | {
        "id": "win",
        "contract": {"targets": ["alarm", "meter", "display"]},
        "status": "selected",
    }
    model["artifact_sha256"] = content_hash(model)
    rows = [
        {"trajectory_id": "train_a", "target": "meter", "index": i + 1}
        for i in range(6)
    ]
    choice = {
        "model": model,
        "route": "warning",
        "checked": [
            {"id": "other", "warnings": [{"trajectory_id": "outside"}]},
            {"id": "win", "warnings": [*rows, rows[0]], "failures": []},
        ],
    }
    data = audit.analyze(choice, ["train_a"])
    assert len(data["outputs_by_parameter"]) == 9
    assert data["rank_upper_bound"] == 4
    assert data["deficit"] == 2
    assert data["witness_outputs"] == {"meter": 6}
    assert (
        audit.analyze(choice | {"recovered": True, "warnings": rows}, ["train_a"])
        == data
    )
    with pytest.raises(ValueError, match="complement"):
        audit.analyze(choice, ["train_b"])
    with pytest.raises(ValueError, match="Missing selected"):
        audit.analyze(choice | {"checked": []}, ["train_a"])


def test_archived_identities_no_new_fit_or_omitted_readings(tmp_path, monkeypatch):
    tasks, _ = _example(tmp_path, monkeypatch, rare=True)
    root, out = tmp_path / "training", tmp_path / "diagnostics"
    audit.archive.run(root, 1, tasks)
    engine = audit.archive.study.engine
    monkeypatch.setattr(engine, "_input", lambda *_: pytest.fail("read benchmark"))
    monkeypatch.setattr(
        engine.candidate_fitting, "fit_candidate", lambda *_: pytest.fail("refit")
    )
    result = audit.run(root, out)
    assert result == audit.run(root, out)
    for records in result["arms"].values():
        assert len(records) == 5
        assert sum(r["deficit"] is None for r in records.values()) == 1
    with pytest.raises(ValueError, match="separate"):
        audit.run(root, root / "new")
    (root / "control" / tasks[0] / "full/choice.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        audit.run(root, out)
