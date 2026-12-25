"""A changed term may leave a path intact or change several claims."""

import numpy as np
import pytest

from scripts.competing_hypotheses import generation as g
from scripts.competing_hypotheses import lag
from scripts.graph_release.topology import Fact, Graph
from scripts.pathway_assessment.specification import Obligation


def test_minimal_companions_and_indirect_route():
    a, b = Fact("a", "b"), Fact("a", "b", "delayed_path")
    c = Fact("v", "b")
    req = (
        Obligation("use", frozenset({a})),
        Obligation("delay", frozenset({b})),
        Obligation("rule", frozenset({c}), forbid=True),
    )

    def assemble(opts):
        e = set()
        if opts["direct"] == "yes":
            e.add(("a", "b"))
        if opts["bridge"] == "yes":
            e.update([("a", "z"), ("z", "b")])
        return Graph(frozenset({"z"}), frozenset(e)), {}

    bank = g.generate(
        [g.Axis(x, ("no", "yes")) for x in ("direct", "bridge")], req, assemble
    )
    p = g.comparisons(bank, req)
    assert p["use"]["status"] == "coupled"
    assert p["use"]["companions"] == [("delay",)]
    assert p["delay"]["status"] == "isolated"
    assert p["rule"]["status"] == "no_rival"
    assert len(p["entire"]["compliant"]) == 2
    assert len(p["entire"]["rivals"]) == 2
    assert bank[1].choice["direct"] == "no" and not bank[1].fails


def test_all_tied_collateral_patterns_and_blocked_search():
    rules = [Obligation(x, frozenset(), extra_semantics=True) for x in "xyz"]
    axes = [g.Axis("edit", ("ok", "y"), ("z",))]

    def build(p):
        return Graph(), {
            x: p["edit"] == "ok" or x not in ("x", p["edit"]) for x in "xyz"
        }

    bank = g.generate(axes, rules, build)
    assert [b.base for b in bank] == [True, True, False]
    assert g.comparisons(bank, rules)["x"]["companions"] == [("y",), ("z",)]
    assert g.comparisons(bank[1:], rules)["x"]["status"] == "no_compliant_candidate"
    with pytest.raises(ValueError, match="capacity"):
        g.generate(axes, rules, build, limit=2)
    with pytest.raises(ValueError, match="Unassessed"):
        g.generate(axes, rules, lambda p: (Graph(), {}))
    with pytest.raises(ValueError):
        g.generate(axes * 2, rules, build)
    with pytest.raises(ValueError):
        g.Axis("x", ("a",), ("a",))


def test_automatic_oppositions_across_all_contexts():
    c = lag.Cascade("R", "D", "G", ("a", "b"), ("h",))
    req = [Obligation("lag", frozenset({Fact("R", "D", "delayed_path")}))]
    bank = g.generate(c.axes(substitutes=("a", "b")), req, lambda p: (c.route(p), {}))
    assert len(bank) == 12
    for h in bank:
        assert (not h.fails) == (h.choice["slow"] == "serial")
        if h.choice["slow"] == "parallel":
            assert Fact("a", "D", "delayed_path") in h.facts
            assert Fact("h", "D") not in h.facts
            assert Fact("R", "D") in h.facts
    with pytest.raises(ValueError):
        c.axes(substitutes=("h",))
    with pytest.raises(ValueError):
        lag.Cascade("r", "r", "b", ())


def test_parallel_uses_real_flows_and_rejects_bad_identity():
    t = np.linspace(0, 4, 17)
    a, b = 0.7, 2.9
    r, v = [-np.expm1(-x * t) / x for x in (a, b)]
    z = (-np.expm1(-b * t) / b - (np.exp(-a * t) - np.exp(-b * t)) / (b - a)) / a
    true = lag.parallel(r, v, z, a=a, b=b, exclusive_active=False)
    assert np.allclose(true, z)
    alt = lag.parallel(2 * r, v, 2 * z, a=a, b=b, exclusive_active=True)
    assert not np.allclose(alt, 2 * z)
    with pytest.raises(ArithmeticError):
        lag.parallel(2 * r, v, 2 * z, a=a, b=b, exclusive_active=False)
    with pytest.raises(ValueError):
        lag.parallel(r, v, z, a=a, b=a, exclusive_active=False)
