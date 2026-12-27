"""Blind text denominators and distinct notions of obligation."""

from copy import deepcopy

import pytest

from scripts.mechanism_scope import propositions as p


def stimulus():
    r = {"citation": "L2", "source": "u1", "target": "y1", "kind": "upstream"}
    info = r | {
        "quote": "Use an intermediate.",
        "reading": "required",
        "origin": "nominated",
        "role": "required",
        "votes": ["required"] * 3,
    }
    extra = info | {
        "kind": "exclusive_relay",
        "reading": "unclear",
        "origin": "grid",
        "votes": ["required", "unclear", "unstated"],
    }
    extra.pop("role")
    f = r | {
        "status": "required",
        "origin": ["process"],
        "reason": "A relay is explicit",
    }
    g = f | {
        "kind": "exclusive_relay",
        "status": "unstated",
        "reason": "No bypass restriction",
    }
    c = {
        "aliases": {"u1": "input", "y1": "out"},
        "claims": [f],
        "property_grid": [g, f],
    }
    scope = {"clauses": [info], "audit_only": [extra]}
    s = {
        "key": "i",
        "analysis": {"paired": {"scope": scope}, "direct": {"scope": deepcopy(scope)}},
        "nominations": [r | {"kind": "hidden_relay"}],
        "aliases": dict(c["aliases"]),
    }
    s["analysis"]["direct"]["scope"]["audit_only"][0]["reading"] = "permitted"
    return s, {"tasks": {"i": c}}


def test_same_question_before_implications():
    s, r = stimulus()
    data = p.panels([s], r)
    assert data["claims"]["direct"]["role"] == 1
    assert data["grid"]["paired"]["n"] == 2
    assert data["grid"]["paired"]["role"] == 1
    assert data["grid"]["direct"]["role"] == 2
    assert data["grid"]["direct"]["exact"] == 1
    assert (
        p.indexed(data["grid"]["rows"])["L2", "u1", "y1", "exclusive_relay"]["policy"][
            "paired"
        ]
        == "audit"
    )


def test_no_replacing_proposition_or_suppressing_unknowns():
    s, r = stimulus()
    item = r["tasks"]["i"]
    item["aliases"]["u1"] = "else"
    with pytest.raises(ValueError, match="channel"):
        p.panels([s], r)
    item["aliases"]["u1"] = "input"
    item["property_grid"] *= 2
    with pytest.raises(ValueError, match="Duplicate"):
        p.panels([s], r)
    item["property_grid"] = item["property_grid"][:1]
    with pytest.raises(ValueError, match="propositions"):
        p.panels([s], r)
    s["analysis"]["paired"]["scope"]["clauses"][0]["quote"] = "replacement"
    with pytest.raises(ValueError, match="Sentence"):
        p.panels([s], r)
