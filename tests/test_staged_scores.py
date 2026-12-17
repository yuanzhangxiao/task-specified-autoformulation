"""Score the same public requirements after whole or incremental readings."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from scripts import score_staged_reader as scoring

LINK = {
    "type": "influence",
    "source": "B",
    "target": "A",
    "delay": "required",
    "feedback": "unspecified",
}
BALANCE = {
    "type": "balance",
    "stock": "A",
    "transport": True,
    "production": True,
    "exchange": True,
}
LABEL = {
    "claims": [
        {"relation": LINK, "force": "optional", "evidence": "L3"},
        {"relation": BALANCE, "force": "required", "evidence": "L4"},
    ],
    "hidden": ["B"],
    "names": {"A": ["power"], "B": ["demand"]},
}


def _reading():
    return {
        "quantities": {
            "A": {"group": "targets", "phrase": "power", "description": True},
            "B": {"group": "hidden", "phrase": "demand", "description": True},
        },
        "statements": {
            f"m{i}": scoring._statement(c)
            for i, c in enumerate(reversed(deepcopy(LABEL["claims"])), 1)
        },
        "issues": [],
    }


def test_roles_direction_and_force_are_separate():
    c = _reading()
    result = scoring.independent(c, LABEL)
    assert result["exact"] and result["supported"] and result["correct_claims"] == 2
    c["statements"]["m2"]["relation"].update(source="A", target="B")
    row = scoring.independent(c, LABEL)
    assert row["force"] and row["type"] and not row["roles"]
    assert not row["match"] and row["correct_claims"] == 1
    c = _reading()
    c["statements"]["m2"]["force"] = "forbidden"
    row = scoring.independent(c, LABEL)
    assert row["roles"] and not row["force"] and not row["match"]
    c = _reading()
    c["statements"]["m1"]["relation"]["production"] = False
    row = scoring.independent(c, LABEL)
    assert row["type"] and row["roles"] and not row["match"]
    c["statements"]["m1"]["relation"] = LINK
    assert not scoring.independent(c, LABEL)["type"]


def test_evidence_hidden_and_extra_claims():
    c = _reading()
    c["statements"]["m2"]["evidence"] = ["L4"]
    row = scoring.independent(c, LABEL)
    assert row["match"] and not row["supported"] and row["correct_cited"] == 1
    c = _reading()
    c["statements"]["m3"] = c["statements"]["m1"]
    row = scoring.independent(c, LABEL)
    assert not row["match"] and row["returned_claims"] == 3
    assert row["correct_claims"] == 2
    c = _reading()
    del c["quantities"]["B"]
    row = scoring.independent(c, LABEL)
    assert not row["hidden"] and not row["match"] and not row["grounding"]["B"]
    c["issues"] = ["failed stage"]
    assert not scoring.independent(c, LABEL)["wrong_accepted"]


def test_historical_scalar_projection_and_full_meaning():
    c = _reading()
    del c["statements"]["m1"]
    c["statements"]["m1"] = c["statements"].pop("m2")
    altered = deepcopy(c)
    altered["statements"]["m1"]["force"] = "forbidden"
    prior = {"relation": {"kind": "no_requirement"}, "support": {}}
    ref = {"force": "optional", "names": LABEL["names"]}
    r = scoring._short(altered, prior, ref, c)
    assert r["match"] and not r["exact"] and not r["force"]
    assert scoring._short(c, prior, ref, c)["exact"]
    with pytest.raises(ValueError, match="highlighted"):
        scoring._short(_reading(), prior, ref, c)


def test_full_document_error_visible_even_with_previews():
    reference = {"m1": {"kind": "transport_source_exchange", "endpoint": "A"}}
    comp = {
        "label": reference,
        "status": "candidate",
        "candidate": True,
        "expanded_exact": False,
        "correct": 0,
        "expected": 1,
        "returned": 1,
    }
    decision = {
        "construction": {"shortlist": ["x", "y"]},
        "reason": "No supporting claim",
    }
    row = scoring._document(_reading(), decision, comp, {"cited": {"m1": True}})
    assert row["wrong_preview"] and row["preview_size"] == 2
    assert row["expected"][0]["relation"] == BALANCE
    assert row["reason"] and not row["supported"]
    with pytest.raises(ValueError, match="Unrecognized"):
        scoring._mechanism({"kind": "unknown"})


def test_paired_resume_rejects_changed_labels(tmp_path):
    folder = tmp_path / "novel"
    folder.mkdir()
    key = folder / "labels.json"
    key.write_text(json.dumps({"abc": LABEL}))
    for arm in scoring.ARMS:
        scoring.sealed_write(
            tmp_path / arm / "contracts.json", {"tasks": {"novel/abc": _reading()}}
        )
    first = scoring.score(tmp_path)
    assert first["whole"] == first["serial"] == scoring.score(tmp_path)["whole"]
    assert first["whole"]["novel"]["total"] == 1
    assert first["whole"]["novel"]["exact"] == 1
    key.write_text(json.dumps({"abc": LABEL | {"hidden": []}}))
    with pytest.raises(ValueError, match="frozen artifact differs"):
        scoring.score(tmp_path)


def test_fail_before_opening_keys_if_arms_are_unpaired(tmp_path):
    for arm in scoring.ARMS:
        scoring.sealed_write(
            tmp_path / arm / "contracts.json", {"tasks": {"novel/" + arm: _reading()}}
        )
    with pytest.raises(ValueError, match="Different case sets"):
        scoring.score(tmp_path)
    with pytest.raises(ValueError, match="Unknown study arm"):
        scoring.score(tmp_path, "../other")
    assert not (tmp_path / "whole/results").exists()
