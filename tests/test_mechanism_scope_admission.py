"""Scope must not legitimize a missing mechanism, a bypass or a forbidden effect."""

from dataclasses import replace

import pytest

from scripts.feedback_paths import audit
from scripts.hypothesis_selection import evidence, policy
from scripts.mechanism_scope import admission, compiler
from tests.test_mechanism_scope_compiler import bind, read
from tests.test_process_evidence_interpret import B, claim, prior


def profile(*edges):
    active = {(e[0], e[1]): e[2] for e in edges}
    return audit.Profile(("z1",), set(active), active, set(), [])


def nominee(p, k):
    c = prior(claim(k))["claims"][0]
    verdict = evidence.classify(c, p, None, [], set(), [])
    return policy.Candidate("x", 0.1, (1, 2), "p", (verdict,), ())


def scope(k, labels):
    base = bind(k)
    return compiler.resolve(B, base, read(base, labels))


def test_bypass_veto_retained_even_in_presence_of_legitimate_route():
    p = profile(("u1", "z1", "+"), ("z1", "y1", "+"))
    q = profile(("u1", "z1", "+"), ("z1", "y1", "+"), ("u1", "y1", "+"))
    indirect = scope("positive_relay", {"upstream": "required"})
    exclusive = scope("exclusive_relay", {"exclusive_relay": "required"})
    assert (
        admission.evaluate(B, nominee(q, "positive_relay"), indirect, q)[0].grade(
            "protected"
        )
        == "supported"
    )
    good = admission.evaluate(B, nominee(p, "exclusive_relay"), exclusive, p)[0]
    bad = admission.evaluate(B, nominee(q, "exclusive_relay"), exclusive, q)[0]
    assert good.grade("protected") == "supported"
    assert bad.grade("protected") == "bypass" and bad.veto("protected")
    with pytest.raises(ValueError, match="formal"):
        admission.evaluate(
            B, nominee(p, "exclusive_relay"), exclusive | {"formal": []}, p
        )


def test_absence_of_a_required_formal_path_blocks_endorsement():
    p = profile(("u1", "y1", "+"))
    s = scope("increases_rate", {"positive_path": "required"})
    g, _ = admission.evaluate(B, nominee(p, "increases_rate"), s, p)
    assert g.grade("protected") == "conflicting" and g.findings[0]["missing"]


def test_returns_sign_only_after_hidden_state_and_unknown_mixed_sign():
    p = profile(("u1", "y1", "+"), ("y1", "z1", "-"), ("z1", "y1", "-"))
    assert admission.route(p, "inhibitory_return", "y1", "y1")["status"] == "consistent"
    assert admission.route(p, "excitatory_return", "y1", "y1")["status"] == "conflict"
    assert evidence.polarity(p, ("y1", "z1", "y1")) == "+"
    with pytest.raises(ValueError):
        admission.route(p, "inhibitory_return", "u1", "y1")
    roles = replace(p, active={("z1", "y1"): "-"})
    assert (
        admission.route(roles, "inhibitory_return", "y1", "y1")["status"]
        == "unresolved"
    )
    mixed = replace(p, active=p.active | {("z1", "y1"): "mixed"})
    assert (
        admission.route(mixed, "inhibitory_return", "y1", "y1")["status"]
        == "unresolved"
    )


def test_prohibitions_need_an_absence_witness():
    banned = scope("increases_rate", {"increases_rate": "forbidden"})
    p = profile(("u1", "z1", "+"), ("z1", "y1", "+"))
    q = profile(("u1", "z1", "+"), ("z1", "y1", "+"), ("u1", "y1", "+"))

    def grade(prof):
        return admission.evaluate(B, nominee(prof, "increases_rate"), banned, prof)[
            0
        ].grade("protected")

    assert grade(p) == "supported"
    assert grade(q) == "conflicting"
    assert grade(replace(q, active=p.active)) == "unresolved"
    assert grade(replace(q, active=q.active | {("u1", "y1"): "mixed"})) == "unresolved"
