"""Compare admissible fit allocation from frozen fitting profiles without scoring."""

import json
from itertools import permutations

import pytest

from autoformalism.research.revision_allocation import allocate


def nomination(names=("x", "y")):
    candidates = {}
    for name in names:
        key = f"saturate:{name}"
        candidates[key] = {
            "id": key,
            "rank": [0.0],
            "source": name,
            "modifier": None,
            "resolved": False,
        }
    for x, y in permutations(names, 2):
        key = f"gate:{x}:{y}"
        candidates[key] = {
            "id": key,
            "rank": [1 + names.index(x)],
            "source": x,
            "modifier": y,
            "resolved": False,
        }
    return {
        "generated": list(candidates),
        "candidates": candidates,
        "triggers": {"fit1": {"passed": False}},
        "supported": [],
    }


def test_cost_matched_evidence_and_exploration_controls():
    n = nomination()
    assert allocate(n, policy="screen")["selected"] == []
    for policy in ("profile", "unary"):
        assert allocate(n, policy=policy)["selected"] == ["saturate:x", "saturate:y"]
    plan = allocate(n, policy="explore")
    assert plan["selected"] == ["gate:x:y", "gate:y:x"]
    assert plan["allocation"] == dict.fromkeys(plan["selected"], "exploratory")
    assert plan["incumbent_retained"]
    assert plan["unused_slots"] == 0
    json.dumps(plan, allow_nan=False)


def test_diverse_cross_source_fit_order_and_zero_slot_budget():
    n = nomination(("x", "y", "z"))
    assert allocate(n, width=4)["selected"] == [
        "gate:x:y",
        "gate:y:x",
        "gate:z:x",
        "gate:x:z",
    ]
    n["generated"].reverse()
    assert allocate(n, width=4)["selected"] == [
        "gate:x:y",
        "gate:y:x",
        "gate:z:x",
        "gate:x:z",
    ]
    n["supported"] = ["saturate:x", "gate:y:x"]
    assert allocate(n, width=3)["selected"] == ["saturate:x", "gate:y:x", "gate:z:x"]
    assert allocate(n, width=0)["selected"] == []


def test_verified_exclusions_override_support_and_exploration():
    n = nomination()
    key = "gate:x:y"
    n["supported"] = [key]
    proof = {key: "a" * 64}
    for policy in ("screen", "explore", "profile", "unary"):
        plan = allocate(n, policy=policy, contradictions=proof)
        assert key not in plan["selected"]
        assert plan["contradictions"] == proof
    for rejected in ({key: "poor profile"}, {"fake": "a" * 64}):
        with pytest.raises(ValueError, match="proof receipt"):
            allocate(n, contradictions=rejected)


def test_resolution_or_absence_of_fit_witness_stops_exploration():
    n = nomination()
    n["supported"] = ["saturate:x"]
    n["candidates"]["saturate:x"]["resolved"] = True
    assert allocate(n)["selected"] == ["saturate:x"]
    n["triggers"]["fit1"]["passed"] = True
    assert allocate(n)["selected"] == []
    n["triggers"].clear()
    assert allocate(n)["selected"] == []


def test_rank_validation_and_single_source_fallback():
    n = nomination(("x",))
    assert allocate(n, width=3)["selected"] == ["saturate:x"]
    assert allocate(n, width=3)["unused_slots"] == 2
    n["candidates"]["saturate:x"]["rank"] = [float("nan")]
    with pytest.raises(ValueError, match="profile rank"):
        allocate(n)
