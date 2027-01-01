"""The conditional follow-up is a slot-preserving filter on a locked menu."""

from types import SimpleNamespace

import pytest

from scripts.information_revision import mask_control as m
from scripts.information_revision.evidence import Evidence
from tests.test_integrated_revision_evidence import TARGETS, pair


def test_refill_is_disjoint_and_does_not_change_incumbent_slots():
    rows = [
        {
            "seed": n,
            "gain": 0.5,
            "graph": n[0],
            "timing": "existing",
            "port": {"source": "u", "receiver": "y", "target": "y", "carrier": "u"},
        }
        for n in ("a", "b", "c", "b2", "d")
    ]
    menu = {"selected": ["a", "b", "c"], "ranked": rows}
    negative = {x["seed"]: x["seed"] in ("a", "c") for x in rows}
    out = m.allocate(menu, negative, 0)
    assert out["removed"] == ["0", "2"] and out["survivors"] == {"1": "b"}
    assert out["refill"] == {"0": "d"}
    with pytest.raises(ValueError):
        m.allocate(menu, negative, 1)
    menu["selected"] = ["a", "b"]
    assert m.allocate(menu, negative, 1)["survivors"] == {"2": "b"}
    with pytest.raises(ValueError):
        m.allocate(menu, {}, 1)


def test_exact_product_proof_and_ambiguous_driver():
    zero = [0.0] * 4
    step = [1.0] * 4
    ev = Evidence(pair((zero, zero), (step, zero), TARGETS))
    graph = {
        "hidden": [],
        "flows": [{"effects": ["+y1"], "shape": "level", "factors": ["u1", "u2"]}],
    }
    vector = {
        "model": graph,
        "addition": None,
        "link": {"target": "y1", "source": "u1"},
    }
    assert m.blocked(ev, ev.pairs, vector) == [["y1", 0, 1, 2]]
    with pytest.raises(ValueError, match="targeted"):
        m.blocked(ev, [], vector)
    ev = Evidence(pair((zero, zero), (step, step), TARGETS))
    assert not m.blocked(ev, ev.pairs, vector)


def test_cannot_call_optimizer_without_an_opportunity(tmp_path):
    with pytest.raises(ValueError, match="authorized"):
        m.qualify(
            SimpleNamespace(), tmp_path, {}, tmp_path, {"added": {}}, "pin", False
        )


def test_exact_regeneration_and_mismatched_inputs():
    from tests.test_protected_functions_routes import matched_problem

    p, _, parent = matched_problem()
    ev = m.Intervals(p.data)
    plan = m.ranking.choose(p, ev, parent)
    owner = SimpleNamespace(point=parent)
    vectors = m._materialize(owner, ev, plan)
    assert [vectors[h] for h in plan["selected"]] == plan["seeds"]
    with pytest.raises(ValueError, match="reproduce"):
        m._materialize(owner, ev, plan | {"seeds": []})
