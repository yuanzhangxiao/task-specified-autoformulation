"""Selection must be reproducible, scoped to one arm and honest about vetoes."""

from dataclasses import replace
from itertools import permutations

import pytest

from scripts.feedback_paths.audit import Profile
from scripts.hypothesis_selection.policy import (
    RULES,
    Candidate,
    choose,
    portfolio,
    signature,
)


def candidate(key, loss, *labels, old=(), cost=2, pattern=None):
    def grades(seq):
        return tuple(
            {
                "source": f"u{i}",
                "target": "y1",
                "kind": "exclusive_relay",
                "veto": v == "bypass",
                "status": "conflict" if v == "bypass" else v,
            }
            for i, v in enumerate(seq)
        )

    return Candidate(key, loss, (cost,), pattern or key, grades(labels), grades(old))


def test_old_claims_cannot_forbid_a_bypass_that_they_never_described():
    p = [
        candidate("numeric", 0.01, "bypass"),
        candidate("indirect", 0.4, "unresolved"),
        candidate("supported", 0.6, "consistent"),
    ]
    for order in permutations(p):
        assert choose(order, "earlier")["key"] == "numeric"
        out = choose(order, "protected")
        assert out["key"] == "supported" and not out["in_original_band"]
        assert out["blocked"] == ["numeric"]
        assert out["common"] == "supported" and out["tier"] == ["supported"]
        assert choose(order, "near")["all_vetoed"]
        assert choose(order, "original")["common"] == "bypass"
    # Re-evaluate only the first arm. Another arm's success cannot be borrowed.
    for method in ("near", "protected"):
        result = choose(p[:1], method)
        assert result["tier"] == [] and result["all_vetoed"]
        assert result["key"] == "numeric" and result["common"] == "bypass"


def test_uncertainty_is_not_rejection_or_support_and_earlier_is_separate():
    pool = [
        candidate("a", 0.1, "conflict", old=("consistent",)),
        candidate("b", 0.103, "unresolved", old=("conflict",)),
        candidate("parent", 0.104, "conflict", old=("unresolved",)),
    ]
    assert choose(pool, "earlier")["key"] == "a"
    assert choose(pool, "original")["key"] == "parent"
    for k in ("near", "protected"):
        result = choose(pool, k)
        assert result["key"] == "b" and result["common"] == "unresolved"
        assert result["in_original_band"]
    assert not portfolio(pool)["supported"]
    for name in RULES:
        assert choose([], name)["key"] == "numerical_only"
        missing = [candidate("a", 0.2), candidate("b", 0.209, cost=1)]
        assert choose(missing, name)["key"] == "b"
        assert choose(missing, name)["common"] == "no_claims"


def test_one_global_band_and_no_unrelated_evidence():
    a = candidate("a", 1.00, "consistent", cost=3)
    b = candidate("b", 1.05, "consistent", cost=2)
    c = candidate("c", 1.06, "consistent", cost=1)
    assert choose([a, b, c], "protected")["key"] == "b"
    for fail in (candidate("d", 0.1), a):
        with pytest.raises(ValueError):
            choose([a, fail], "near")
    with pytest.raises(ValueError):
        replace(a, loss=float("nan"))
    with pytest.raises(ValueError):
        replace(a, findings=({**a.findings[0], "veto": True},))


def test_frontier_keeps_incomparable_hypotheses_and_all_explanations():
    pool = [
        candidate("a", 0.4, "conflict", "consistent"),
        candidate("b", 0.3, "consistent", "conflict"),
        candidate("c", 0.5, "consistent", "consistent"),
        candidate("d", 0.6, "consistent", "consistent", pattern="c"),
        candidate("e", 0.9, "conflict", "conflict"),
    ]
    p = portfolio(pool)
    assert p["frontier"] == ["a", "b", "c"]
    assert set(p["hypotheses"]) == {"a", "b", "c", "e"}
    assert p["hypotheses"]["c"]["members"] == ["c", "d"]
    assert p["hypotheses"]["c"]["representative"] == "c"
    assert p["supported"] == ["c", "d"]


def test_changing_internal_names_or_order_does_not_create_new_science():
    def tag(a, b, sign):
        e = {("u1", a): "+", (a, b): "-", (b, "y1"): sign}
        p = Profile(("z1", "z2"), set(e), e, None, [])
        return signature(p, [])

    assert tag("z1", "z2", "-") == tag("z2", "z1", "-")
    assert tag("z1", "z2", "-") != tag("z1", "z2", "+")
