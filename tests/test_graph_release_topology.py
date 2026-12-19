"""Causal closure, cycles, distinguishing initial readings and public clauses."""

import pytest

from scripts.graph_release.topology import Fact, Graph, public_clauses
from tests.test_history_certificate import _spec


def test_feedback_can_store_history_but_input_start_alone_cannot():
    g = Graph(
        frozenset({"x", "y"}),
        frozenset({("v", "y"), ("u", "b"), ("b", "x"), ("x", "b"), ("b", "d")}),
        frozenset({("a", "x")}),
    )
    facts = g.support(frozenset({"y", "d", "x"}))
    assert Fact("v", "y", "memory") in facts
    assert Fact("v", "y", "delayed_path") not in facts
    assert Fact("u", "d", "delayed_path") in facts
    assert Fact("a", "d", "initial") in facts
    assert not any(x.source == "a" and x.kind != "initial" for x in facts)
    assert Fact("x", "x") in facts
    assert Fact("y", "y") not in facts
    assert Fact("u", "x", "delayed_path") not in facts


def test_initialization_and_formula_are_checked_before_reachability():
    model = _spec()
    g = Graph.from_spec(model)
    assert Fact("u", "y", "initial") in g.support({"y"})
    model["graph"]["initializers"]["z"]["scope"] = "trajectory"
    with pytest.raises(ValueError, match="shared"):
        Graph.from_spec(model)
    model = _spec()
    model["formula"]["equations"]["z"] = "not_authorized"
    with pytest.raises(ValueError):
        Graph.from_spec(model)


def test_disjunction_and_prohibition_do_not_invent_endpoint():
    c = {
        "targets": ["x", "y"],
        "required_inputs": ["u"],
        "required_paths": [{"source": "x", "target": "y", "kind": "delayed_path"}],
        "forbidden_paths": [{"source": "v", "target": "x"}],
    }
    clauses, bans = public_clauses(c)
    assert clauses == (
        {Fact("u", "x"), Fact("u", "y")},
        {Fact("x", "y", "delayed_path")},
    )
    assert bans == {Fact("v", "x"), Fact("v", "x", "initial")}
    c["required_paths"][0]["kind"] = "uncertain"
    with pytest.raises(ValueError):
        public_clauses(c)
