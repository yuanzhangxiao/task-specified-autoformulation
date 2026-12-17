"""Training-only joint search. Preserve positive requirements and prohibitions."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import (
    integrated_specification,
    joint_construction,
    transfer_panel,
)
from scripts import run_integrated_training as engine
from scripts import run_joint_rehearsal as joint
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


def _plan(c, rows):
    return joint_construction.requests(
        c, rows, integrated_specification.assess(c, rows)
    )


def test_search_adds_response_without_rewriting_public_task():
    c, rows = transfer_panel.train_case("linear")
    c.update(
        required_inputs=[],
        required_paths=c["required_paths"][1:],
        requirements=c["requirements"][1:],
    )
    original = deepcopy(c)
    plan = _plan(c, rows)
    pool = joint_construction.generate(plan, rows, 2)
    assert c == original
    assert pool["response_obligations"] == [["drive", "receiver"], ["drive", "source"]]
    assert [r["target"] for r in pool["additional_search_paths"]] == ["source"]
    assert len(pool["candidates"]) == 2
    assert [r["origin"] for r in pool["provenance"]].count("isolated_delay") == 1
    assert all(not r["missing_effects"] for r in pool["provenance"])
    assert joint_construction.generate(_plan(c, rows[::-1]), rows[::-1], 2) == pool


def test_matching_signals_are_required_before_inference():
    c, rows = transfer_panel.train_case("linear")
    banned = c | {"forbidden_paths": [{"source": "drive", "target": "receiver"}]}
    with pytest.raises(ValueError, match="conflict"):
        _plan(banned, rows)
    c["auxiliaries"] = ["drift"]
    for row in rows:
        row["auxiliaries"] = {"drift": row["inputs"]["drive"]}
    plan = _plan(c, rows)
    assert not plan["required"] and plan["open_inputs"] == ["drive"]
    bad = integrated_specification.assess(c, rows)
    bad["evidence"]["pathways"]["drive"]["source"]["excluded"]["independent"] = {}
    with pytest.raises(ValueError, match="Inconsistent"):
        joint_construction.requests(c, rows, bad)


def test_required_path_must_survive_and_its_effect_must_be_active(monkeypatch):
    c, s, rows = _case()
    c["required_inputs"] = []
    plan = _plan(c, rows)
    assert plan["required"] == [["u", "y"]]
    record = engine.candidate_fitting.fit_candidate(c, s, rows, calls_per_start=90)
    assert not joint_construction.check(plan, s, rows, record)
    # Exact prediction on an unrelated endpoint would not suffice.
    monkeypatch.setattr(
        joint_construction.common_admission,
        "qualify",
        lambda *a: {"inputs": {"u": {"sensitivity": {"targets": {}}}}, "reasons": []},
    )
    assert "unresolved fitted response u -> y" in joint_construction.check(
        plan, s, rows, record
    )
    record["fit"]["effective_sources"]["y"] = []
    assert "missing response u -> y" in joint_construction.check(plan, s, rows, record)


def test_one_policy_from_reader_to_decision_and_resume(tmp_path, monkeypatch):
    c, s, rows = _case()
    run = _panel_run(tmp_path, monkeypatch, c, s, rows)
    # This fixture's synthetic constructor checks its contract argument.
    # Verify that it receives the search extension, not a rewritten public role.
    generate = engine.integrated_roster.generate

    def verify(guided, train, limit):
        assert guided == _plan(c, train)["revised"]
        result = generate(c, train, limit)
        result["provenance"][0]["origin"] = "fixture"
        return result

    monkeypatch.setattr(engine.integrated_roster, "generate", verify)
    root = tmp_path / "joint"
    result = run(root, calls=90, joint=True)
    assert result["status"] == "selected"
    assert result["required_effects"] == [["u", "y"]]
    assert result["unconfirmed_inputs"] == ["d", "v"]
    assert sealed_read(root / "model.json")["contract"] == c
    assert result == run(root, calls=90, joint=True)
    with pytest.raises(ValueError, match="differs"):
        run(root, calls=90)


def test_folds_partition_only_whole_training_events():
    ids = [f"train_{i}" for i in range(13)]
    folds = joint.splits(ids)
    assert folds == joint.splits(ids[::-1])
    assert folds.pop("full") == []
    assert {len(v) for v in folds.values()} == {3, 4}
    assert sorted(n for v in folds.values() for n in v) == sorted(ids)
    for invalid in (ids + ids, ids[:3], [*ids, "val_0"], [*ids, "test_1"]):
        with pytest.raises(ValueError):
            joint.splits(invalid)
