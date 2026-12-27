"""Nonnegative orthants are certified only when all required faces point inward."""

from dataclasses import replace

from scripts.feedback_paths.graph import Flow
from scripts.flow_verifier import domains, engine, transfers
from tests.test_flow_verifier_actors import flow, realization
from tests.test_flow_verifier_transfers import Q


def exchange(*more):
    r = realization(
        flow("u1 z1", "-z1", "+z2"),
        flow("z2", "-z2", "+y1"),
        flow("y1", "-y1"),
        *more,
        hidden=("stock", "zero"),
    )
    r.activity.slopes["u1", "z1"] *= -1
    r.activity.points["z2"][0] = 0
    return r


def test_inward_flow_from_an_empty_stock():
    r = exchange()
    c = domains.certified(r)
    assert c["from_zero"] == ["z2"]
    assert c["invariant"] == ["y1", "z1", "z2"]
    assert transfers.exclusive(r, Q)["status"] == "unresolved"
    assert transfers.exclusive(domains.for_transfer(r, c), Q)["status"] == "consistent"
    result = engine.refine(r, Q, {})
    assert result["status"] == "consistent" and result["domain_certificate"] == c
    assert "z2" not in r.safe
    r.activity.points["z2"][0] = -1
    assert "z2" not in domains.for_transfer(r, c).safe


def test_boundary_alarm_propagates_in_both_directions():
    r = exchange(flow("u1", "-z1"))
    c = domains.certified(r)
    assert not c["invariant"] and set(c["unproved_terms"]) == {"z1", "z2", "y1"}
    c = domains.certified(exchange(flow("", "-z2")))
    assert c["invariant"] == ["z1"] and not c["from_zero"]
    assert (
        domains.certified(exchange(Flow(("-z2",), "inhibit", ("z2",))))["from_zero"]
        == []
    )
    assert not domains.certified(exchange(Flow(("+z2",), "sin", ("u1",))))["from_zero"]
    assert domains.certified(exchange(Flow(("-z2",), "hill", ("z2",))))[
        "from_zero"
    ] == ["z2"]


def test_fitted_negative_gain_and_unsigned_driver_do_not_leak():
    r = exchange()
    c = domains.certified(replace(r, gains=(-1.0, 1.0, 1.0)))
    assert not c["from_zero"]
    c = domains.certified(replace(r, safe=r.safe - {"u1"}))
    assert not c["from_zero"]
    r = realization(flow("u1", "+z1"), hidden=("signed",))
    assert "z1" not in domains.certified(r)["invariant"]
    assert not domains.certified(replace(r, endpoint="level"))["available"]
