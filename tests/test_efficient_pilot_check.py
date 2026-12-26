"""A shape comparison alone misses shifted, malformed or invalid predictions."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.efficient_assessment.pilot_check import (
    _positions,
    _provenance,
    _receipt,
    check_curve,
    inspect_event,
    replay,
)


def test_shape_preserving_shift_is_still_reported():
    x = {"z": 1.0}
    assert not check_curve(x, 3, {"z": "positive"}, {"z": [1.0, 2.0, 3.0]})["issues"]
    bad = check_curve(x, 3, {"z": "positive"}, {"z": [-1.0, 0.0, 1.0]})
    assert bad["issues"] == ["changed_start/z", "domain/z"]
    assert bad["violations"] == {"z": 2}
    assert not check_curve({"x": 0.0}, 2, {"x": "nonnegative"}, {"x": [0.0, 0.0]})[
        "issues"
    ]


@pytest.mark.parametrize(
    "values", [[1.0, False], [1.0, float("nan")], [1.0, 2.0, 3.0], ["1", 1], None]
)
def test_only_numeric_samples_of_declared_length(values):
    with pytest.raises(ValueError):
        check_curve({"a": 1.0}, 2, {"a": "positive"}, {"a": values})


def test_missing_prediction_never_gets_a_score_and_unknown_request_rejected():
    q = {"inputs": {}, "auxiliaries": {}, "covariates": {}, "time": [0.0, 1.0, 2.0]}
    r = {**q, "targets": {"x": [1.0, 2.0, 1.0]}}
    a = {**q, "initial": {"x": 1.0}}
    arm = {"status": "forecast", "predicted": {"x": [1.0, 0.0, 1.0]}}
    d = {"x": "signed"}
    s = {"x": 2.0}
    assert inspect_event(r, a, arm, d, s)["nmse"] == 0.5
    lost = {"status": "not_issued", "predicted": None, "reason": "no model"}
    assert inspect_event(r, a, lost, d, s)["nmse"] is None
    with pytest.raises(ValueError):
        inspect_event(r, {**a, "targets": deepcopy(r["targets"])}, arm, d, s)
    with pytest.raises(ValueError):
        inspect_event(r, {**a, "initial": {"x": True}}, arm, d, s)
    with pytest.raises(ValueError):
        inspect_event(r, a, arm, d, {"x": 0.0})


def test_split_boundary_and_receipt_safety(tmp_path):
    assert _positions(4, "A") == ([0, 2], [1, 3])
    assert _positions(4, "B") == ([1, 3], [0, 2])
    assert _positions(4, "full") == ([0, 1, 2, 3], [0, 1, 2, 3])
    with pytest.raises(ValueError):
        _positions(4, "unknown")
    with pytest.raises(ValueError):
        _receipt(tmp_path, "rows/../example", {})


def test_numeric_identity_and_nonissuance_are_preserved():
    from scripts.efficient_assessment.pilot_check import _issued

    names = {"number_1": "x"}
    valid = {"predicted": {"x": [1.0, 0.0]}}
    _issued({"predicted": {"number_1": [1.0, 0.0]}}, names, valid)
    with pytest.raises(ValueError):
        _issued({"predicted": {"number_1": [1.0, False]}}, names, valid)
    with pytest.raises(ValueError):
        _issued({"failed": "domain"}, names, valid)
    _issued(
        {"failed": "domain"},
        names,
        {"status": "not_issued", "reason": "domain", "predicted": None},
    )


def test_evidence_cannot_turn_a_fallback_into_a_primary_prediction():
    prediction = {"method": "persistence", "fallback": True, "model": "control"}
    arm = {
        "source": "persistence",
        "fallback": True,
        "model": "control",
        "graph": None,
        "revision": None,
    }
    row = {
        "arms": {"pipeline": arm},
        "commitments": {
            "method": "abc",
            "fit_receipt": "123",
            "numerical_record": content_hash(prediction),
            "controls": content_hash({}),
        },
    }
    receipt = {"method": "abc", "fit": "123"}
    _provenance(row, prediction, {}, receipt)
    with pytest.raises(ValueError, match="Unverified"):
        _provenance(row, prediction, {"extra": {}}, receipt)
    arm["fallback"] = False
    with pytest.raises(ValueError, match="Unverified"):
        _provenance(row, prediction, {}, receipt)


def test_reversal_requires_both_extrema_from_one_model():
    events = []
    rows = []
    for i, values in enumerate(([1, 4, 2], [1, 3, 5])):
        arms = {
            name: {
                "model": "m",
                "fallback": False,
                "status": "forecast",
                "predicted": {"y": list(values)},
            }
            for name in ("pipeline", "linear", "persistence")
        }
        arms["persistence"]["predicted"]["y"] = [1, 1, 1]
        events.append({"index": i, "arms": arms})
        rows.append(
            {"trajectory_id": str(i), "time": [0, 1, 2], "targets": {"y": values}}
        )
    w = {
        "kind": "order_reversal",
        "time_min_max": [2, 1],
        "left_minus_right": [-3, 1],
        "pair": ["0", "1"],
        "target": "y",
    }
    d = {
        "assessment": {
            "components": {
                "path": {"strongest_index": 0},
                "other": {"strongest_index": None},
            }
        },
        "witnesses": [w],
    }
    events[0]["arms"]["linear"]["predicted"]["y"][1] = 2
    original = replay(rows, events, d)
    assert original["other"]["status"] == "no_witness"
    case = original["path"]["arms"]
    assert case["pipeline"]["predicted"] == [-3, 1] and case["pipeline"]["same_sign"]
    assert not case["linear"]["same_sign"] and not case["persistence"]["same_sign"]
    events[0]["arms"]["pipeline"]["fallback"] = True
    events[0]["arms"]["linear"]["status"] = "not_issued"
    blocked = replay(rows, events, d)["path"]["arms"]
    assert blocked["pipeline"] == {"status": "no_common_primary"}
    assert blocked["linear"] == {"status": "missing"}
    with pytest.raises(ValueError, match="original event order"):
        replay(rows, events[::-1], d)
    w.update(kind="difference", time=1, values=[4, 3])
    assert replay(rows, events, d)["path"]["observed"] == [1]
    w.update(time=2)
    with pytest.raises(ValueError, match="comparison changed"):
        replay(rows, events, d)
