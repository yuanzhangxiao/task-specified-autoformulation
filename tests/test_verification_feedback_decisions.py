"""Uncertainty, pairing and scientific protection on unfamiliar role names."""

from dataclasses import asdict

import pytest

from scripts.flow_verifier.language import Claim
from scripts.verification_feedback import decisions as d


def reading(kind="path", label="unresolved", reason="reachability", role="required"):
    q = Claim(
        kind, "stimulus", "response", "none" if kind == "path" else "internal", role
    )
    return asdict(q) | {
        "status": label,
        "basis": reason,
        "citation": "l",
        "evidence": {},
        "veto": False,
    }


def test_numerical_trigger_is_joint_and_needs_all_observations():
    f = reading("opposing_recovery", reason="incomplete_counteraction")
    yes = {"pass": True}
    drift = {"pass": False, "reason": "changed_response"}
    wrong = {"pass": False, "reason": "not_opposing"}
    e = f["evidence"]
    e.update(
        expected=[1, -1],
        fitted=[1, -1],
        matched=2,
        reproduced=2,
        missing_controls=False,
        attribution={"x": [yes, drift], "y": [wrong, yes]},
    )
    assert d.precision_actors(f) == ("x",) and not d.requests([f])
    e.update(missing_controls=True)
    assert not d.precision_actors(f)
    e.update(missing_controls=False, fitted=[1, 0], reproduced=1)
    assert not d.precision_actors(f) and d.route(f) == "edit_response"
    e.update(
        fitted=[1, -1], reproduced=2, attribution={"a": [yes, wrong], "b": [wrong, yes]}
    )
    assert not d.precision_actors(f) and d.route(f) == "test_attribution"
    e["attribution"]["a"] = [yes]
    with pytest.raises(ValueError):
        d.precision_actors(f)


def test_failures_cannot_be_moved_to_another_target_or_ignored():
    assert not d.requests(
        [reading(reason="integration"), reading(reason="needs_proof")]
    )
    a = reading(label="consistent")
    b = reading(label="conflict") | {"target": "alternative"}
    c = reading()
    assert d.differences([a, b], [c, b | {"status": "consistent"}]) == {
        "lost": [0],
        "passed": [1],
        "softened": [],
        "new_conflicts": [],
        "protected": False,
    }
    assert d.differences([b], [b | {"status": "unresolved"}])["softened"] == [0]
    assert not d.differences([c], [c | {"status": "conflict"}])["protected"]
    with pytest.raises(ValueError):
        d.differences([a], [b])
    assert d.requests([a, b])[0].action == "edit_conflict"
    assert not d.requests(
        [
            reading(role="optional"),
            reading(reason="unavailable_variation"),
            reading(role="forbidden", reason="absence_not_proved"),
        ]
    )
    assert (
        d.route(reading("opposing_recovery", reason="measurement_or_matching"))
        == "need_observations"
    )


def test_strata_and_forecast_are_distinct_and_never_promote_incomplete_readings():
    rows = {
        "p": {"checks": [reading()], "loss": 0.01, "cost": [1], "grade": "unresolved"},
        "q": {
            "checks": [reading(label="conflict")],
            "loss": 0.03,
            "cost": [1],
            "grade": "conflicting",
        },
        "s": {
            "checks": [reading(label="consistent")],
            "loss": 0.08,
            "cost": [1],
            "grade": "supported",
        },
    }
    result = d.select(rows, False)
    assert result["complete"]["primary"]["key"] == "p"
    assert (
        not result["complete"]["scientific"]
        and result["declared"]["scientific"]["key"] == "s"
    )
    assert d.launches(rows, "p", set(rows), challenge=True) == {
        "p": ["primary", "unresolved"],
        "q": ["conflicting"],
    }
    assert not d.launches(rows, "s", set(rows), challenge=False)
    assert d.ceiling(0) == 0.0001 and d.ceiling(1) == 1.05
