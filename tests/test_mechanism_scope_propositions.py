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
        "quote": info["quote"],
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
        "units": [],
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


def test_unresolved_reference_is_shown_but_not_a_forced_label():
    s, r = stimulus()
    r["tasks"]["i"]["property_grid"][0]["status"] = "uncertain"
    grid = p.panels([s], r)["grid"]
    assert grid["uncertain_reference"] == 1
    assert grid["paired"]["n"] == 1 and len(grid["rows"]) == 2
    assert grid["direct"]["n"] == 1
    r["tasks"]["i"]["property_grid"][0]["quote"] = "fixed after seeing answers"
    with pytest.raises(ValueError, match="Sentence"):
        p.panels([s], r)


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


def test_filtering_optional_never_clears_a_required_obstacle():
    from scripts.mechanism_scope import diagnostic

    r = {
        "property": "upstream",
        "source": "u",
        "target": "y",
        "citation": "L1",
        "status": "conflict",
    }
    g = r | {"property": "adaptation", "status": "unresolved"}
    cert = {
        ("L1", "u", "y", "hidden_relay"): {"reference": "unstated"},
        ("L1", "u", "y", "adaptation"): {"reference": "required"},
    }
    case = {"covered": True, "supported": False, "blocked": [r]}

    def grade(a):
        return diagnostic.inspect(a, cert)["conclusion"]

    assert grade(case) == "only optional obstacles"
    assert grade(case | {"blocked": [r, g]}) == "required obstacle remains"
    assert (
        grade(case | {"blocked": [g, r | {"citation": "L5"}]})
        == "insufficient comparison"
    )
    assert grade(case | {"covered": False}) == "insufficient comparison"
    with pytest.raises(ValueError, match="endorsement"):
        grade(case | {"supported": True})
