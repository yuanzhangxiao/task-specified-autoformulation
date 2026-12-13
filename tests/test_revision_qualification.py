"""Selection and sealed receipt boundaries for the joint revision study."""

from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.revision_qualification import select
from autoformalism.staged_topology import content_hash
from scripts import run_revision_fitting as runner


def _arm(loss, passed=True):
    return {
        "passed": passed,
        "metrics": {
            "nmse": loss,
            "reference": {"improved": True, "reasons": [], "event_regressions": []},
        },
    }


def test_preserve_warm_incumbent():
    a = {"start": _arm(0.02), "pooled": _arm(0.01, False), "protected": _arm(0.019)}
    assert select(a) == "protected"
    ref = a["protected"]["metrics"]["reference"]
    ref["event_regressions"] = ["train_0"]
    assert select(a) == "start"
    ref["event_regressions"] = []
    ref["improved"] = False
    assert select(a) == "start"
    a["protected"]["metrics"]["reference"] = None
    assert select(a) == "start"


def test_cold_choice_independent_of_reference():
    a = {"pooled": _arm(0.01, False), "protected": _arm(0.019)}
    assert select(a) == "protected"
    a["protected"]["metrics"]["reference"] = None
    assert select(a) == "protected"
    a["protected"]["passed"] = False
    assert select(a) is None


def test_parent_receipt_and_membership(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.search, "SOURCE", tmp_path)
    item = {
        "parent_id": "p",
        "start": "warm",
        "panel": "a",
        "task": "t",
        "form": "both",
    }
    case = item | {
        "selected": "both",
        "fit_ids": ["train_0"],
        "kind": "natural",
        "parent": {"graph": {}},
    }
    receipt = sealed_write(tmp_path / "cases" / "p.json", {"result": case})
    cases = {"p": receipt["artifact_sha256"]}
    rows = [{"trajectory_id": "train_0"}]
    assert runner._parent(item, rows, cases) == case["parent"]
    with pytest.raises(ValueError, match="Different parent"):
        runner._parent(item, rows, {"p": "bad"})
    with pytest.raises(ValueError, match="Different parent"):
        runner._parent(item, [], cases)
    with pytest.raises(ValueError, match="accepted"):
        runner._parent(item | {"form": "direct"}, rows, cases)


def test_freeze_and_idempotent_replay(tmp_path: Path, monkeypatch):
    key = "cold-run"
    rows = [{"trajectory_id": "train_0"}]
    omitted = [{"trajectory_id": "train_1", "inputs": {"i": [0, 0, 1]}}]
    item = {
        "task": "example",
        "panel": "panel",
        "driver": "i",
        "spec": {"revision": {"baseline": 0}},
    }
    inputs = ({}, item, rows)
    result = {"fit_ids": ["train_0"], "arms": {"pooled": {"fit": None}}}
    with pytest.raises(ValueError, match="overlap"):
        runner._forecast(inputs, result, rows, None)
    plan = {"artifact_sha256": "abc", "omitted": {"panel": ["train_1"]}}
    fit = sealed_write(
        tmp_path / "fits" / f"{key}.json",
        {"upstream": content_hash(["abc", key]), "result": result},
    )
    frozen = sealed_write(
        tmp_path / "frozen.json", {"plan": "abc", "fits": {key: fit["artifact_sha256"]}}
    )
    args = (
        tmp_path,
        plan,
        {key: inputs},
        {"example": rows + omitted},
        {key: None},
        frozen,
    )
    original = runner._forecast

    def forecast(*values):
        assert sealed_read(tmp_path / "frozen.json") == frozen
        return original(*values)

    monkeypatch.setattr(runner, "_forecast", forecast)
    summary = runner._assess(*args)
    assert summary["results"][key]["changed_input_events"] == ["train_1"]
    monkeypatch.setattr(
        runner, "_forecast", lambda *_: pytest.fail("unexpected replay")
    )
    assert summary == runner._assess(*args)
    bad = deepcopy(frozen)
    bad["fits"][key] = "changed"
    with pytest.raises(ValueError, match="Changed qualification"):
        runner._assess(*args[:-1], bad)
