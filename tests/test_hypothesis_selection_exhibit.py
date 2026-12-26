"""Check provenance, text escaping and duplicate prediction handling."""

import json
from copy import deepcopy

import pytest

from scripts.hypothesis_selection import exhibit, release


def test_cannot_execute_proposed_hypotheses_or_literal_reviewer_text():
    text = 'a < b </script><script>throw new Error("bad")</script> & !'
    page = exhibit.render({"hypothesis": text})
    payload = page.split('<script type="application/json" id="data">')[1].split(
        "</script>"
    )[0]
    assert text not in page and json.loads(payload)["hypothesis"] == text
    assert ".innerHTML" not in page


def test_independent_review_binds_sealed_folds_slots_and_public_requirements():
    plan = {"issued": "after", "selection": "before"}
    frontier = {"code": "opaque"}
    data = {"results": {"plan": plan, "systems": {"case": frontier}}}
    chain = {**plan, "artifact_sha256": "external", "tasks": {}}
    arms = {a: {r: {} for r in exhibit.RULES} for a in exhibit.ARMS}
    for f in ("A", "B", "full"):
        task = "opaque/" + f
        confirmed = chain["tasks"][task] = {"choices": {}, "fallbacks": {}}
        frontier[f] = {}
        for a in arms:
            for r in arms[a]:
                key = r + "/" + a
                frontier[f][key] = {"selection": "saved", "fallbacks": 0}
                confirmed["choices"][key] = "saved"
                confirmed["fallbacks"][key] = []
                arms[a][r][f] = {
                    "system": "case",
                    "arm": a,
                    "selector": r,
                    "fold": f,
                    "task": task,
                    "slot": "saved",
                    "fallback_rows": [],
                    "note": "on support",
                    "unit_verdicts": {"memory": "U", "transfer": "C"},
                    "whole": "C",
                }
    review = {
        "metadata": {"chain": "external"},
        "artifact_sha256": "review",
        "systems": {"case": arms},
    }
    for update in (
        {"unit_verdicts": {"memory": "R"}},
        {"unit_verdicts": {"memory": "A", "transfer": "C"}},
        {"unit_verdicts": {"memory": "?", "transfer": "C"}},
        {"unit_verdicts": {"memory": "R", "transfer": "C"}},
        {"whole": "R"},
        {"slot": "other"},
        {"task": "opaque/B"},
        {"fallback_rows": [1]},
    ):
        bad = deepcopy(review)
        bad["systems"]["case"]["D"]["protected"]["A"].update(update)
        with pytest.raises(ValueError):
            exhibit.attach_review(data, bad, chain)
    with pytest.raises(ValueError):
        exhibit.attach_review(data, review, chain | {"selection": "different"})
    assert "independent" not in data
    before = deepcopy(data["results"])
    exhibit.attach_review(data, review, chain)
    assert data["independent"]["systems"]["case"]["full"]["saved"]["overall"] == "C"
    assert data["results"] == before


def test_matched_events_share_everything_except_one_schedule_or_start():
    base = {
        "time": [0, 1, 2],
        "inputs": {"drive": [1, 1, 1]},
        "auxiliaries": {},
        "targets": {"x": [2, 1, 0], "y": [0, 1, 2]},
        "covariates": {"c": 1},
    }
    initial = base | {"targets": {"x": [3, 0, 0], "y": [0, 7, 0]}}
    sustained = base | {"inputs": {"drive": [1, 2, 2]}}
    assert exhibit.matched_pairs([sustained, initial, base]) == [
        {"base": 2, "compare": 1, "kind": "initial value", "name": "x"},
        {"base": 2, "compare": 0, "kind": "signal versus constant", "name": "drive"},
    ]
    for change in (
        {"time": [0, 2, 4]},
        {"covariates": {"c": 2}},
        {"inputs": sustained["inputs"]},
    ):
        assert not exhibit.matched_pairs([initial | change, base])
    different_end = base | {"targets": {"x": [2, 66, 88], "y": [0, 3, 5]}}
    assert not exhibit.matched_pairs([different_end, base])


def test_curves_are_shared_by_exact_fitted_identity_and_event_only():
    forecasts = {
        "indices": [0],
        "forecasts": [
            {
                "arms": {
                    label: {
                        "selected": ("x" if label == "protected/H" else "y"),
                        "predicted": {
                            "signal": [1, 3 if label == "protected/H" else 0]
                        },
                    }
                    for label in release.LABELS
                }
            }
        ],
    }
    ratings = {"events": [{"event": 0, "scores": {}}]}
    entries = [{"id": "pulse"}]
    exhibit._join(entries, forecasts, ratings, "A")
    section = entries[0]["omitted"]
    assert set(section["curves"]) == {"x", "y"}
    assert section["curves"][section["selection"]["protected/H"]]["signal"][-1] == 3
    with pytest.raises(ValueError, match="assignment"):
        exhibit._join(entries, forecasts, ratings, "B")
    wrong = deepcopy(ratings)
    wrong["events"][0]["event"] = 1
    with pytest.raises(ValueError, match="assignment"):
        exhibit._join(entries, forecasts, wrong, "full")
