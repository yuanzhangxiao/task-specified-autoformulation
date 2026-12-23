"""The ablation scorer accepts only the original public schedules and matched fits."""

import pytest

from scripts.formal_ablations import design, evaluate


def test_only_the_method_is_rebound():
    data = {
        "split": "train",
        "method": design.controls()["primary_method"],
        "batch": [{"x": 1}],
    }
    assert evaluate._schedules(data, "new", "train") == data | {"method": "new"}
    for wrong in ("test", "val"):
        with pytest.raises(ValueError):
            evaluate._schedules(data, "new", wrong)
    with pytest.raises(ValueError):
        evaluate._schedules(data | {"method": "unknown"}, "new", "train")
    with pytest.raises(ValueError):
        evaluate.archive("unregistered")


def test_training_loss_must_match_all_targets_and_events():
    event = {"event": "e", "fallback": False, "per_target": {"a": 1.0, "b": 2.0}}
    expected = {"e": {"c": 2.0, "d": 1.0}}
    names = {"c": "b", "d": "a"}
    evaluate._check_loss({"events": [event]}, expected, names)
    for change in (
        {"event": "f"},
        {"fallback": True},
        {"per_target": {"a": 2.0, "b": 1.0}},
        {"per_target": {"a": 1.0}},
    ):
        with pytest.raises(ValueError):
            evaluate._check_loss({"events": [event | change]}, expected, names)
