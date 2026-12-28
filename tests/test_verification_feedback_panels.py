"""No selected survivor can stand in for an unrelated failed invitation."""

from scripts.verification_feedback import menus, panels
from tests.test_verification_feedback_decisions import reading


def test_one_parent_per_missing_graph_then_case_and_cohort():
    conf = {
        "grade": "conflicting",
        "cost": [1],
        "checks": [reading("route_via", "conflict", "no_ordered_route")],
    }
    rows = {
        "a": conf | {"loss": 0.8},
        "b": conf | {"loss": 0.7},
        "c": conf | {"loss": 0.9},
        "good": {
            "grade": "supported",
            "loss": 0.1,
            "cost": [1],
            "checks": [reading(label="consistent")],
        },
    }
    keys = {"a": "same", "b": "same", "c": "other", "good": "ok"}
    assert panels.starters("joint", rows, keys, "good") == {
        "b": ["conflicting", "route"],
        "c": ["route"],
    }
    assert panels.starters("small", rows, keys, "good") == {"b": ["conflicting"]}
    assert panels.starters("current", rows, keys, "good") == {}
    packet = {"rows": rows, "keys": {"a": "same"}}
    assert menus.request(packet, "good") == "no_edit"
    assert menus.request(packet, "b") == "unavailable_equations"
    assert menus.request(packet, "a") == "construct"
    assert panels.starters("joint", rows, keys, "b")["b"] == [
        "primary",
        "conflicting",
        "route",
    ]
