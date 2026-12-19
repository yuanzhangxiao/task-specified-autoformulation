"""Scoring is post-lock, outcome-blind at replay, and retains all missing rows."""

import pytest

from scripts.graph_release import final_panel as p
from tests.test_graph_release_construct import records
from tests.test_graph_release_score_panel import _panels


def test_missing_is_not_zero_and_an_omission_must_be_scored_once(monkeypatch):
    rows = records()
    case, _ = _panels(rows)

    def stub(q, events):
        assert "targets" not in events[0]
        return [{"y": [2.0] * len(events[0]["time"])}]

    monkeypatch.setattr(p.frozen, "predict", stub)
    choices = {
        k: {
            "route": "warning",
            "engine": "signed",
            "reason": "x",
            "action": "x",
            "artifact_sha256": "hash",
            "base": {},
            "payload": {"choice": {"model": {"fit": {"scales": {"y": 1.0}}}}},
        }
        for k in case["folds"]
    }
    out = p._score(rows, case, choices)
    assert out["stats"]["forecasted"] == len(rows)
    choices["fold-1"]["route"] = "abstain"
    assert p._score(rows, case, choices)["stats"]["nmse"] is None
    case["folds"]["fold-2"]["omit"] += case["folds"]["fold-1"]["omit"][:1]
    with pytest.raises(ValueError, match="twice"):
        p._score(rows, case, choices)
