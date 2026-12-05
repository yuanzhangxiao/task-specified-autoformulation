"""Unit tests for data-independent memory nomination from sealed training decisions."""

import math

import pytest

from autoformalism.research.automatic_memory_repair import nominate_memory_repairs


def _case():
    def entry(carrier, cost):
        return {"carrier": carrier, "kind": "scalar", "cost": cost}

    def model(coefficient):
        return {
            "target": "anonymous_y",
            "terms": [
                {"kind": "constant", "channels": [], "coefficient": coefficient},
                {"kind": "level", "channels": ["anonymous_y"], "coefficient": -1},
            ],
            "train_nmse": 99,
        }

    return {
        "original_id": "prior",
        "entries": {"prior": entry("prior", 0), "one": entry("revised", 3)},
        "models": {"prior": model(0.0), "one": model(2)},
        "decision": {
            "status": "minimum_found",
            "certified": True,
            "minimum_cost_certified": True,
            "minimum_cost": 3,
            "adequate": ["one"],
        },
        "drivers": ["current_B", "current_A"],
        "triggered": True,
    }


def test_expands_each_public_driver_from_minimum_and_matched_original_control():
    case = _case()
    result = nominate_memory_repairs(**case)
    assert result["status"] == "nominated"
    assert result["eligible_parents"] == ["one"]
    assert len(result["starts"]) == 2
    for start_id, start in result["starts"].items():
        actions = [a for a in result["actions"].values() if a["start"] == start_id]
        assert {(a["kind"], tuple(a["drivers"]), a["added_cost"]) for a in actions} == {
            ("retain", (), 0),
            ("scalar", (), 0),
            ("lag", ("current_A",), 4),
            ("lag", ("current_B",), 4),
        }
        assert all(a["cost"] == a["added_cost"] + start["parent_cost"] for a in actions)
        assert set(start["model"]) == {"id", "terms", "target"}
    assert {tuple(s["roles"]) for s in result["starts"].values()} == {
        ("original_control",),
        ("minimum",),
    }
    assert result == nominate_memory_repairs(
        **(case | {"drivers": case["drivers"][::-1]})
    )
    assert result == nominate_memory_repairs(**(case | {"max_total_cost": 7}))


def test_complete_ties_preserve_distinct_starts_and_merge_duplicates():
    case = _case()
    case["decision"]["adequate"] = ["twinned", "other", "one"]
    case["entries"]["twinned"] = case["entries"]["one"]
    case["entries"]["other"] = case["entries"]["one"]
    duplicate = case["models"]["one"].copy()
    duplicate["terms"] = list(reversed(duplicate["terms"]))
    duplicate["train_nmse"] = 0.0
    case["models"]["twinned"] = duplicate
    changed = case["models"]["one"].copy()
    changed["terms"] = [dict(t) for t in changed["terms"]]
    changed["terms"][0]["coefficient"] = math.nextafter(2.0, math.inf)
    case["models"]["other"] = changed
    result = nominate_memory_repairs(**case)
    assert result["eligible_parents"] == ["one", "other", "twinned"]
    assert len(result["starts"]) == 3
    assert len(result["actions"]) == 12
    assert sorted(sorted(s["endpoint_ids"]) for s in result["starts"].values()) == [
        ["one", "twinned"],
        ["other"],
        ["prior"],
    ]
    case["decision"]["adequate"].reverse()
    assert result == nominate_memory_repairs(**case)


def test_unchanged_minimum_is_its_own_control():
    case = _case()
    case["decision"].update(minimum_cost=0, adequate=["prior"])
    result = nominate_memory_repairs(**case)
    assert len(result["starts"]) == 1
    (start,) = result["starts"].values()
    assert start["roles"] == ["original_control", "minimum"]
    assert len(result["actions"]) == 4


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"triggered": False}, "training_trigger_absent"),
        ({"drivers": []}, "no_public_drivers"),
        ({"max_total_cost": 6}, "no_affordable_scalar_minimum"),
        ({"decision": {"certified": False}}, "upstream_minima_uncertified"),
        (
            {
                "decision": {
                    "certified": True,
                    "status": "no_adequate_repair",
                    "adequate": [],
                }
            },
            "no_upstream_adequate_endpoint",
        ),
    ],
)
def test_abstentions_never_recruit_a_substitute_parent(changes, reason):
    result = nominate_memory_repairs(**(_case() | changes))
    assert result["status"] == "abstained"
    assert result["reason"] == reason
    assert result["starts"] == result["actions"] == {}


def test_excluded_nonscalar_ties_are_recorded():
    case = _case()
    case["entries"]["other"] = {"carrier": "second", "kind": "product", "cost": 3}
    case["decision"]["adequate"].append("other")
    result = nominate_memory_repairs(**case)
    assert result["eligible_parents"] == ["one"]
    assert result["skipped"] == {"other": "requires_scalar_carrier"}
    case["decision"]["adequate"] = ["other"]
    assert nominate_memory_repairs(**case)["status"] == "abstained"


def test_violations_in_role_cost_or_vector_are_rejected():
    case = _case()
    with pytest.raises(ValueError, match="target cannot"):
        nominate_memory_repairs(**(case | {"drivers": ["anonymous_y"]}))
    with pytest.raises(ValueError, match="distinct"):
        nominate_memory_repairs(**(case | {"drivers": ["u", "u"]}))
    case["decision"]["minimum_cost"] = 4
    with pytest.raises(ValueError, match="disagrees"):
        nominate_memory_repairs(**case)
    case["decision"]["minimum_cost"] = 3
    case["models"]["one"]["terms"][0]["coefficient"] = math.nan
    with pytest.raises(ValueError, match="finite fitted"):
        nominate_memory_repairs(**case)
