import pytest

from scripts.guarded_completion import diagnostic


def test_same_error_can_pass_a_mean_ceiling_but_miss_one_target():
    original = {
        "loss": 0.01,
        "per_target": [0.0002, 0.0198],
        "per_event": [0.006, 0.014],
    }
    changed = {
        "loss": 0.01,
        "per_target": [0.00031, 0.01969],
        "per_event": [0.005, 0.015],
    }
    x = diagnostic.losses(original, changed)
    assert x["target_1"]["violation"]
    assert not x["target_2"]["violation"] and not x["mean"]["violation"]
    assert x["worst"]["violation"]
    with pytest.raises(ValueError):
        diagnostic.losses(original, changed | {"per_target": [0.01]})
