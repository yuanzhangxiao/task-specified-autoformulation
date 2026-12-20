"""Public, evidence-based activation and immutable comparison modes."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.graph_choice import __main__ as cli
from scripts.graph_choice import commands, intervals, policy


def _bundle():
    stage = {
        "roles": {"contract": {"family": "feedback"}},
        "order": ["feedback"],
        "oscillator": "Need sustained oscillation evidence at constant command",
    }
    return (
        {"decision": stage},
        None,
        {"name": None, "public": content_hash(["prompt", []])},
    )


def test_no_comparison_on_missing_evidence(tmp_path, monkeypatch):
    b = _bundle()
    monkeypatch.setattr(intervals.prepare, "source", lambda p: ("prompt", []))
    monkeypatch.setattr(intervals.plateau, "provisional", lambda *_: None)
    monkeypatch.setattr(
        intervals.plateau, "solve", lambda *_: pytest.fail("unnecessary")
    )
    assert intervals._decision(tmp_path, b, train=True)["use"] is None
    b[0]["decision"]["roles"]["contract"] = None
    assert (
        intervals._decision(tmp_path, b, train=True)["reason"]
        == "unchanged_public_policy"
    )


def test_same_rule_on_interval_and_whole_inputs(tmp_path, monkeypatch):
    b = _bundle()
    monkeypatch.setattr(intervals.prepare, "source", lambda p: ("prompt", []))
    monkeypatch.setattr(intervals.plateau, "provisional", lambda *_: {"trigger": True})
    fitted = []
    monkeypatch.setattr(
        intervals.plateau, "solve", lambda path, k, rows: fitted.append(k)
    )

    def read(_, rows, k):
        assert rows == []
        loss = 2.0 if k == "v3" else 0.1
        selection = {
            "nmse": loss,
            "command_change": 0.0,
            "plateau_penalty": 0.0,
            "risk": loss,
        }
        return {"model": {"optimizer": {"selection": selection}}, "receipt": "fit" + k}

    monkeypatch.setattr(intervals.cold, "read", read)
    decision = intervals._decision(tmp_path, b, train=True)
    assert decision["use"] == "v4"
    assert decision == intervals._decision(tmp_path, b, train=False)
    assert sorted(fitted) == ["cycle", "oscillator"]
    b[-1]["public"] = "unknown"
    with pytest.raises(ValueError, match="Different training"):
        intervals._decision(tmp_path, b, train=True)


def test_selector_is_unique(tmp_path):
    assert cli.strategy(tmp_path) is policy
    (tmp_path / commands.FOLDER).mkdir()
    assert cli.strategy(tmp_path) is commands
    (tmp_path / intervals.FOLDER).mkdir()
    with pytest.raises(ValueError, match="Conflicting"):
        cli.strategy(tmp_path)


def test_altered_record_fails_before_forecast(tmp_path, monkeypatch):
    b = _bundle()
    b[-1]["artifact_sha256"] = "key"
    record = {
        "choice": {"use": None},
        "scientific_assessment": "unresolved",
        "plan": "pin",
    }
    monkeypatch.setattr(commands, "_parent", lambda *_: b)
    monkeypatch.setattr(intervals, "_record", lambda *a, **kw: deepcopy(record))
    saved = deepcopy(record)
    saved["choice"]["use"] = "v3"
    monkeypatch.setattr(intervals, "sealed_read", lambda p: saved)
    with pytest.raises(ValueError, match="Changed interval"):
        intervals.predict(tmp_path, [{}])
    with pytest.raises(ValueError, match="nonempty"):
        intervals.predict(tmp_path, [])
