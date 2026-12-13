"""Check evaluation boundaries and reporting of failures after interpretation."""

import numpy as np
import pytest

from scripts import audit_extension_refits as refits
from scripts import report_role_constraints as report
from scripts import run_role_constraints as experiment
from scripts import score_role_constraints as score


def test_omission_diagnostic_preserves_actual_disagreements():
    rule = {"initialization": "causal", "m2": {"stock": "x", "endpoint": "z"}}
    reply = {"initialization": "causal", "m2": {"stock": "none", "endpoint": "z"}}
    assert report._omissions(reply, rule) == "m2.stock = x"
    assert reply["m2"]["stock"] == "none"
    assert report._omissions(rule, rule) == "Already agrees"
    assert report._omissions(reply, {}) == "No rule assignment"
    assert report._omissions({}, rule) == "Incomplete reply"
    reply["m2"]["endpoint"] = "x"
    assert report._omissions(reply, rule) == "Different decision"


def test_public_recovery_uses_only_training_rows(monkeypatch):
    load = experiment.run.base.events

    def only_training(path, split):
        assert split == "train"
        return load(path, split)

    monkeypatch.setattr(experiment.run.base, "events", only_training)
    settings, rows = experiment.inputs()
    assert rows.keys() == settings["inputs"].keys()
    assert settings["releases"].keys() == rows.keys() | settings["abstentions"].keys()
    assert rows.keys().isdisjoint(settings["abstentions"])
    for t, release in settings["releases"].items():
        if "independent_noise" in release or "_t2_" in release:
            assert t in rows
            assert "reviewed_profile" not in settings["inputs"][t]["contract"]


def test_covered_inputs_can_still_fail_intervention():
    record = {
        "choice": None,
        "attempts": {},
        "finding": {"status": "covered"},
        "initial": {"reasons": []},
        "fit": {"effective_sources": {"x": ["u"], "y": ["x"]}},
        "audit": {
            "reasons": ["u single-event contrast unresolved"],
            "nmse": 0.008,
            "input_use": {"u": {"contrast": {"pairs": []}, "comparison_target": "y"}},
        },
    }
    records = {
        "a": record,
        "b": record | {"attempts": {"direct": {}}},
        "c": record | {"choice": "both", "attempts": {"both": {}}},
        "d": {"choice": "parent", "attempts": {}},
        "e": {"choice": None, "initial": {"reasons": ["domain"]}, "attempts": {}},
    }
    summary = score._training(records, {k: {"task": "demo"} for k in records}, "demo")
    assert summary["qualified"] == 2
    assert summary["repairs"] == 1
    assert summary["attempted_repair"] == 2
    assert sum(summary["first_barriers"].values()) == 3
    (skipped,) = summary["skipped"]
    assert skipped["candidate"] == "a" and skipped["receiving"] == ["x"]
    assert skipped["target"] == "y"


def test_event_audit_reports_after_first_rejection():
    curve = {
        "trajectory_id": "train_a",
        "observed": {"x": [1, 0], "y": [1, 0]},
        "predicted": {"x": [0, 2], "y": [0, 0]},
    }
    scores = refits._events([curve], {"y": 1, "x": 2}, np.array([[0.1, 0.1]]))
    assert scores == [{"event": "train_a", "target": "x", "limit": 0.1, "error": 1}]
    with pytest.raises(ValueError, match="Inconsistent"):
        refits._events([curve], {"y": 1, "x": 2}, np.array([[0.1]]))
