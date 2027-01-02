"""Exercise duplicate handling, support preferences, eligibility and abstention."""

import pytest

from scripts.boundary_portfolio import choose
from scripts.discovery_llm import protocol as p
from scripts.joint_admission import policy
from tests.test_boundary_portfolio_approve import service
from tests.test_boundary_portfolio_derive import prior


def test_ranking_preserves_evidence_and_handles_near_ties():
    a = {
        "group": 1.002,
        "loss": 0.13,
        "supported": True,
        "service": "a",
        "identity": "a",
        "slot": "a",
        "size": [2, 6, 6],
        "arm": "joint",
    }
    b = a | {
        "group": 1.01201,
        "size": [2, 5, 5],
        "arm": "levels",
        "service": "b",
        "identity": "b",
    }
    assert choose.rank([a, b]) == b
    assert choose.rank([b, a]) == b
    assert choose.rank([a, b | {"group": 1.02}]) == a
    assert choose.rank([a, b | {"group": 0.03, "supported": False}]) == a
    assert choose.rank([b, a, a | {"group": 0.4, "slot": "c"}])["slot"] == "c"
    assert choose.rank([]) is None
    with pytest.raises(ValueError, match="score"):
        choose.rank([a | {"group": float("nan")}])


def test_apply_stops_on_no_invitation_and_rejects_modified_record():
    prob, pt = prior()
    s = service(prob, pt)
    arms = dict.fromkeys(policy.ARMS, s)
    receipt = {
        "winners": dict.fromkeys(policy.ARMS),
        "incumbent": p.digest(s),
        "action": "outside",
        "work": {},
    }
    policies, r = choose.apply(prob, arms, receipt)
    assert all(o == s for o in policies.values())
    assert r["terminal"]["status"] == "not_invited"
    policies, r = choose.apply(prob, arms, receipt | {"full": {}, "action": "declined"})
    assert r["derived"] and r["pool"] == "guarded"
    assert policies["terminal"] != policies["pool"]
    with pytest.raises(ValueError, match="incumbent"):
        choose.apply(prob, arms, receipt | {"incumbent": "altered"})
    with pytest.raises(ValueError, match="decision"):
        choose.apply(
            prob,
            arms,
            receipt | {"winners": receipt["winners"] | {"levels": {"slot": "fake"}}},
        )
