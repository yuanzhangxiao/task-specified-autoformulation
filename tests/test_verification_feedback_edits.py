"""Examples with arbitrary external names and unfamiliar combinations of roles."""

from dataclasses import replace

import pytest

from scripts.feedback_paths.graph import Model
from scripts.flow_verifier.language import Claim
from scripts.joint_construction.compose import term
from scripts.verification_feedback import edits
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_nominate import pair


def original():
    return Model(
        ("signed",),
        (
            term("+y1", "z1"),
            term("-y1", "y1"),
            term("+z1", "y1"),
            term("-z1", "z1"),
            term("+y1", "u1"),
        ),
    )


def test_role_join_optional_and_declared_measured_actor():
    m = original()
    q = Claim("gain_via", "u1", "y1", "internal")
    opts = list(edits.local(brief(), m, q))
    assert any(
        {("u1", "z1"), ("z1", "y1")} <= p.edges and p.hidden == ("stock",)
        for k, p in opts
        if k == "join"
    )
    assert not list(edits.local(brief(), m, replace(q, role="optional")))
    b = pair("pump", "gust", "level", "drift")
    result = list(edits.local(b, m, replace(q, actor="y2")))
    assert any(
        {("u1", "y2"), ("y2", "y1")} <= p.edges for k, p in result if k == "join"
    )
    assert all(p.hidden == m.hidden for k, p in result)
    with pytest.raises(ValueError):
        list(edits.local(brief(), m, replace(q, actor="y2")))


def test_flow_specific_insertion_keeps_clearance_and_donor():
    b = brief()
    outflow = term("-y1", "u1", "y1")
    m = Model(("stock",), (term("-z1", "u1", "z1", also="+y1"), outflow))
    q = Claim("exclusive_production", "u1", "y1", "internal")
    edits_found = list(edits.local(b, m, q))
    assert edits_found
    for _, p in edits_found:
        p.validate(b)
        assert outflow in p.flows
        assert term("-z2", "z2", also="+y1") in p.flows
        assert any(f.effects == ("-z1", "+z2") for f in p.flows)
        assert m.flows[0] not in p.flows


def test_eliminate_extra_terms_preserving_an_unrelated_endpoint():
    q = Claim("accumulated_opposition", "u1", "y1", "internal")
    m = original()
    tie = term("-z1", "u1", also="+y1")
    m = replace(m, flows=(*m.flows[:-1], tie))
    reduced = [
        p
        for k, p in edits.local(brief(), m, q)
        if k == "integrate" and p.hidden == ("signed",)
    ]
    assert reduced and all(
        term("+y1", "u1") in p.flows and ("z1", "z1") not in p.edges for p in reduced
    )
    assert ("z1", "z1") in m.edges
    assert {k for k, _ in edits.local(brief(), m, replace(q, role="forbidden"))} == {
        "cut"
    }
    assert any(
        any(f.effects == ("-y1", "-z1") for f in p.flows)
        for _, p in edits.local(
            brief(), m, Claim("common_loss", "y1", "y1", "internal")
        )
    )
