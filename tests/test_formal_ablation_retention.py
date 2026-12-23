"""The tracing calculation never reuses a later, different proposal as evidence."""

import pytest

from scripts.formal_ablations import retention


def test_absolute_and_relative_thresholds():
    assert retention.window({"observed": 4, "tolerance": 2}) == (2, 6)
    assert retention.window({"observed": 4}) == (2, 8)
    with pytest.raises(ValueError):
        retention.window({"observed": 0})


def test_veto_on_one_training_observation():
    def pick(v):
        x = {"observed": 3, "tolerance": 1, "predicted": v, "ok": abs(v - 3) <= 1}
        shape = {"row": 0, "output": 0, "tests": {"max": x}}
        return {
            "blocked": ["feature/0/0/max"],
            "review": {"report": {"shapes": [shape]}},
        }

    def reason(a, b):
        return retention._flags(pick(a), pick(b), [{"event": "e"}], ["u"])

    assert reason(1.9, 2.1)[0] == {
        "event": "e",
        "target": "u",
        "criterion": "max",
        "observed": 3,
        "minimum": 2,
        "maximum": 4,
        "alternative": 1.9,
        "retained": 2.1,
        "interval": None,
    }
    with pytest.raises(ValueError):
        reason(3, 2)
