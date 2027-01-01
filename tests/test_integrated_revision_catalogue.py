"""The decision consumes the evidence in both branches, without fitting."""

from dataclasses import replace

import pytest

from scripts.feedback_paths import graph
from scripts.flow_verifier.language import Claim, Line, Program
from scripts.information_revision import catalogue, regenerate
from scripts.information_revision.intervals import Intervals
from tests.test_integrated_revision_invariance import relabel
from tests.test_protected_functions_routes import matched_problem


def _keys(p, r):
    return {k: graph.restore(p.data.brief, v["model"]).key for k, v in r.items()}


def test_decline_and_bounded_replacement_in_both_streams():
    problem, _, _ = matched_problem()
    a = catalogue.build(problem)
    assert a == catalogue.build(problem)
    assert set(a["streams"]) == {"positional", "joint"}
    for detail in a["streams"].values():
        assert detail["counts"].get("contradiction", 0) > 0
    source, reject, repaired = [a["arms"][k] for k in catalogue.ARMS]
    assert len(reject) < len(repaired) <= len(source) <= 40
    assert len(repaired) % 2 == 0
    assert all(repaired[k] == v for k, v in reject.items())
    ev = Intervals(problem.data)
    for row in repaired.values():
        assert not ev.missing(graph.restore(problem.data.brief, row["model"]).edges)
    r = relabel(problem)
    fresh = catalogue.build(r)
    for arm in catalogue.ARMS:
        assert _keys(r, fresh["arms"][arm]) == _keys(problem, a["arms"][arm])


def test_no_graph_when_information_and_formal_ban_conflict():
    p, _, parent = matched_problem()
    q = Claim("path", "u2", "y1", "none", "forbidden")
    other = replace(
        p, context=replace(p.context, program=Program((Line("L1", (q,), (), False),)))
    )
    m = catalogue.build(other)
    assert m["arms"]["unchanged"]
    assert m["arms"]["screen"] == m["arms"]["regenerate"] == {}
    ev = Intervals(p.data)
    old = graph.restore(p.data.brief, parent["model"])
    with pytest.raises(ValueError, match="budget"):
        regenerate.generate(p, ev, [old], set(), 11)
