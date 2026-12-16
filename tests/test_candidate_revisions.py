"""A revision cannot replace numerical recovery or bypass a public check."""

import json
from copy import deepcopy

import pytest

from scripts import candidate_revisions as policy
from scripts import run_candidate_revisions as run
from scripts import score_candidate_revisions as score
from tests.test_candidate_fitting import _case
from tests.test_observed_intermediate import _data, _spec


def test_training_only_end_to_end_and_resume(tmp_path, monkeypatch):
    contract = {
        "mode": "system",
        "targets": ["temperature"],
        "target_domains": {"temperature": "positive"},
        "external_inputs": ["forcing"],
        "required_inputs": ["forcing"],
        "auxiliaries": ["temp"],
        "units": dict.fromkeys(["forcing", "temp", "temperature"], "arbitrary"),
        "initialization_mode": "common_hidden_preparation",
        "directions": [],
        "requirements": [],
        "required_paths": [],
    }
    spec = _spec()
    spec["evidence"]["assignments"] = []
    packet = {"contract": contract, "candidates": [spec], "train": _data()}
    parent, root = tmp_path / "before", tmp_path / "after"
    monkeypatch.setattr(run.parents.fitting_intake, "prepare", lambda *_: packet)
    monkeypatch.setattr(run.parents, "_identity", lambda: {"src": "stable"})
    control = run.parents.run(parent, ["basin"], calls_per_start=150)
    assert control["rows"][0]["decision"] == "repair_path"
    assert control["rows"][0]["search_calls"] == 0
    assert control["rows"][0]["structural_error"]["status"] == "complete"
    summary = run.run(parent, root)
    assert all(r["structural_error"]["status"] == "complete" for r in summary["rows"])
    result = score.score(parent, root)
    case = result["cases"]["basin-00"]
    assert case["action"] == "retain" and case["selected"] == "basin-00-intermediate-03"
    item = case["trials"][0]
    assert item["nmse"] < 1e-8
    # The target-only refit can change the reconstructed state substantially.
    assert item["audit"]["intermediate"]["nmse"] < policy.intermediate.checks.MEAN_LIMIT
    assert not item["audit"]["reasons"]
    monkeypatch.setattr(
        run, "fit_candidate", lambda *a, **kw: pytest.fail("repeated fit")
    )
    assert run.run(parent, root) == summary
    assert score.score(parent, root) == result
    with pytest.raises(ValueError, match="distinct"):
        run.run(parent, parent)
    path = parent / "basin-00.json"
    record = json.loads(path.read_text())
    record["result"]["decision"]["action"] = "retain"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        score.score(parent, root)


def test_verify_parent_and_preserve_numerical_stop():
    c, s, rows = _case()
    result = policy.fitting.fit_candidate(c, s, rows, calls_per_start=6)
    assert result["decision"]["action"] == "continue_fit"
    assert policy.propose(c, s, rows, result)["proposals"] == []
    with pytest.raises(ValueError, match="Wrong fit"):
        policy.propose(c, s, rows[:-1], result)
    with pytest.raises(ValueError, match="train"):
        policy.propose(c, s, [rows[0] | {"trajectory_id": "val_000"}], result)
    result["feedback"]["action"] = "review_equations"
    with pytest.raises(ValueError, match="Inconsistent"):
        policy.propose(c, s, rows, result)


def test_repeated_error_controls_nominations_and_never_uses_target_as_forcing():
    c, s, rows = _case()
    for i, row in enumerate(rows):
        row["targets"]["y"] = [3, 6 + (i == 2), 8 + 2 * (i == 2), 6 + 2 * (i == 2)]
    parent = policy.fitting.fit_candidate(c, s, rows, calls_per_start=150)
    assert parent["decision"]["action"] == "review_equations"
    frozen = deepcopy((s, parent))
    proposals = policy.propose(c, s, rows, parent)["proposals"]
    assert proposals[0]["name"] == "refit"
    assert proposals[0]["spec"]["formula"]["parameters"] == parent["fit"]["parameters"]
    children = {o["spec"]["revision"]["driver"]: o["spec"] for o in proposals[1:]}
    # Only train_2 varies u. Neither persistent error is on that event.
    assert set(children) == {"y", "d"}
    child = children["y"]
    assert child["graph"]["initializers"]["revisionZ"]["public_initials"] == []
    model = policy.solver._Rollout(child["graph"], child["formula"], ["y"], 2)
    assert "y" not in model.forcings
    assert set(model.readings) == {"y"}
    assert frozen == (s, parent)
    parent["numerical_agreement"] = False
    with pytest.raises(ValueError, match="stable evidence"):
        policy.propose(c, s, rows, parent)


def test_original_misses_survive_an_empty_child_feedback_packet():
    c, s, rows = _case()
    for i, row in enumerate(rows):
        row["targets"]["y"] = [3, 6 + (i == 2), 8 + 2 * (i == 2), 6 + 2 * (i == 2)]
    p = policy.fitting.fit_candidate(c, s, rows, calls_per_start=150)
    result = score._compare({"train": rows, "contract": c}, s, p, s, {"fit": p["fit"]})
    assert len(result["points"]) == len(p["feedback"]["persistent"]) > 1
    assert result["point_mse"] == result["previous_point_mse"]
    assert "original point outside error floor" in result["reasons"]
    with pytest.raises(ValueError, match="scales"):
        score._compare({}, s, p, s, {"fit": p["fit"] | {"scales": {"y": 1.234}}})


def test_lower_nmse_does_not_overrule_fitting_or_protection():
    parent = {"decision": {"action": "review_equations"}, "nmse": 0.01}
    a = {
        "id": "a",
        "added": 2,
        "nmse": 1e-7,
        "action": "retain",
        "audit": {"reasons": []},
    }
    bad = [a | {"action": "continue_fit"}, a | {"audit": {"reasons": ["lost event"]}}]
    hold = score.choice(parent, bad)
    assert hold["selected"] is None and hold["action"] == "review_equations"
    preferred = a | {"added": 0, "id": "same", "nmse": 0.001}
    assert score.choice(parent, [a, preferred])["selected"] == "same"
