"""A channel rename can change a label but never a fitted coordinate."""

from copy import deepcopy

from scripts.feature_revision import invariance as label


def test_complete_role_reversal_and_preserve_original():
    item = {"groups": [{"route": {"route": {"driver": "x"}}}, {"coords": [1, 2]}]}
    expected = deepcopy(item)
    mapping = {"x": "b", "x2": "a"}
    result = label._alias(item, mapping)
    assert item == expected
    assert result["groups"][0]["route"]["route"]["driver"] == "b"
    assert result["groups"][1] == item["groups"][1]
    r = {"selected": {"rule": {"route": {"driver": "x"}, "target": "x2"}}}
    assert label._answer(r, mapping) == {
        "selected": {"rule": {"route": {"driver": "b"}, "target": "a"}}
    }
    assert label._answer({"selected": None}, mapping) == {"selected": None}


def test_changed_adjustable_coordinate_is_visible_even_if_no_model_passes():
    s = {
        "calls": 2,
        "mode": "refit",
        "objective": "shape",
        "steps": [1.0],
        "coords": [2],
        "stop": "budget",
        "extra": 0,
        "integrations": 0,
        "audits": [],
    }
    assert label._slot(s) != label._slot(s | {"coords": [1]})
