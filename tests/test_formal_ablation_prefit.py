"""Verify both traversals and a real fit-first control on an outside example."""

from copy import deepcopy
from itertools import product

import pytest

from scripts.formal_ablations import prefit
from scripts.graph_release import pool
from scripts.graph_release.topology import Fact, Graph
from tests.test_candidate_fitting import _case


def test_forward_independent_reference_on_cycles_and_initializers():
    g = Graph(
        frozenset({"x", "y"}),
        frozenset({("u", "x"), ("x", "y"), ("y", "x"), ("v", "a"), ("x", "a")}),
        frozenset({("a", "x"), ("y", "y")}),
    )
    all_names = frozenset("xyuva")
    required = frozenset(
        Fact(*p)
        for p in product(
            all_names, all_names, ("path", "initial", "memory", "delayed_path")
        )
    )
    facts = prefit.forward(g, required)
    assert facts == g.support(all_names)
    assert Fact("u", "y", "delayed_path") in facts
    assert Fact("v", "a", "memory") not in facts
    assert Fact("a", "y", "initial") in facts
    with pytest.raises(ValueError, match="Unrecognized"):
        prefit.forward(g, frozenset({Fact("x", "x", "instant")}))


def test_compare_orders_preserve_all_admitted_results():
    c, v, rows = _case()
    rules = pool.compile_cuts(c, rows)
    early, late = [prefit.compare_one(c, v, rows, rules, b) for b in (True, False)]
    prefit.agree({"k": early}, {"k": late})
    assert early["fit"]["calls"] and early["accepted"]
    with pytest.raises(ValueError, match="Common solve"):
        prefit.agree({"k": early}, {"k": late | {"loss": 1e12}})
    with pytest.raises(ValueError, match="Incomplete"):
        prefit.agree({"k": early}, {})


def test_a_missing_path_is_excluded_regardless_of_the_achieved_loss():
    c, v, rows = _case()
    start = deepcopy((c, v, rows))
    v["graph"]["sources"]["y"].remove("u")
    v["formula"]["equations"]["y"] = "a*d+c*v"
    del v["formula"]["parameters"]["b"]
    c["required_inputs"] = []
    rules = pool.compile_cuts(c, rows)
    a, b = [prefit.compare_one(c, v, rows, rules, q) for q in (True, False)]
    assert a["proof"]["graph"]["training_missing"]
    assert not a["accepted"] and a["fit"] is None
    assert b["fit"]["calls"] and not b["accepted"]
    prefit.agree({"k": a}, {"k": b})
    assert prefit._answer({"k": a})["best"] is None
    assert rows == start[-1]
    with pytest.raises(ValueError, match="Invalid skip"):
        prefit.agree({"k": a}, {"k": a})
