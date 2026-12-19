"""Require value-bound training comparisons and report conditional coverage."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.graph_release import score_panel as s
from tests.test_graph_release_construct import PROMPT, records


def _panels(rows):
    folds = {}
    compare = {}
    for f, omit in s.panel.orion_complements.complements(
        [r["trajectory_id"] for r in rows]
    ).items():
        subset = [r for r in rows if r["trajectory_id"] not in omit]
        folds[f] = {"public": content_hash([PROMPT, subset]), "omit": omit}
        compare[f] = {"sha256": content_hash(subset), "hold": omit.copy()}
    return {"folds": folds}, {"prompt": content_hash(PROMPT), "folds": compare}


def test_identical_prompt_and_ids_do_not_match_different_measurements():
    rows = records()
    case, study = _panels(rows)
    assert s._match(PROMPT, rows, case, study)
    altered = deepcopy(rows)
    altered[0]["targets"]["y"][-1] += 1
    assert not s._match(PROMPT, altered, case, study)
    study["folds"]["fold-1"]["hold"] = []
    with pytest.raises(ValueError, match="Mismatch within"):
        s._match(PROMPT, rows, case, study)


def test_total_retains_missing_event_and_rejects_bad_denominators(monkeypatch):
    rows = records()
    case, _ = _panels(rows)

    def stub(q, events):
        return [{"y": [2.0] * len(events[0]["time"])}]

    monkeypatch.setattr(s.release, "forecast", stub)
    decisions = {
        key: {
            "artifact_sha256": "x",
            "route": "warning",
            "work": {},
            "engine": "signed",
            "reason": "unidentified",
            "graph_review": {},
            "stage": "fit",
            "model": {"fit": {"scales": {"y": 1}}},
        }
        for key in case["folds"]
    }
    report = s._report(case, decisions, rows, None)
    assert report["stats"]["forecasted"] == len(rows)
    decisions["fold-1"].update(route="abstain", model=None)
    partial = s._report(case, decisions, rows, None)
    assert partial["stats"]["nmse"] is None
    totals = s.total({"a": report, "b": partial})
    assert totals["complete"] == 1
    assert totals["expected"] == 12 and totals["abstained"] == 2
    assert totals["issued"] == 10 and totals["warnings"] == 10
    assert totals["complete_panel_mean"] == report["stats"]["nmse"]
    duplicate = case["folds"]["fold-1"]["omit"][0]
    case["folds"]["fold-2"]["omit"].append(duplicate)
    with pytest.raises(ValueError, match="twice"):
        s._report(case, decisions, rows, None)


def test_do_not_upgrade_a_numerical_refusal(tmp_path, monkeypatch):
    rows = records()
    case, _ = _panels(rows)
    monkeypatch.setattr(s.panel, "data", lambda *args: (PROMPT, rows))
    monkeypatch.setattr(
        s, "sealed_read", lambda *args: {"route": "abstain", "reason": "unresolved_fit"}
    )
    monkeypatch.setattr(s.release, "route", lambda *args: "signed")
    with pytest.raises(ValueError, match="rerouting"):
        s.decisions(tmp_path / "test", case, tmp_path, {"test/full": {}})
