"""Contrast checks must respect supplied controls and ending times."""

from copy import deepcopy

from scripts.feedback_paths import behavior


def event():
    return {
        "time": list(range(9)),
        "targets": {"a": [1, 2, 4, 3, 2, 2, 1, 1, 1]},
        "inputs": {"u": [0, 0, 1, 1, 1, 1, 1, 1, 0]},
        "covariates": {},
        "auxiliaries": {},
    }


def mock(rows):
    return [
        {"arms": {arm: {"predicted": r["targets"]} for arm in behavior.METHODS}}
        for r in rows
    ]


def test_no_credit_for_release_or_zero_excursion():
    x = event()
    x["targets"]["a"] = [1, 2, 4, 4, 4, 4, 4, 4, 2]
    (example,) = behavior.sustained([x], mock([x]))
    assert example["last"] == 7 and example["observed"]["remaining"] == 1
    x["targets"]["a"] = [0] * 9
    (blank,) = behavior.sustained([x], mock([x]))
    assert blank["observed"]["remaining"] is None
    x["inputs"]["v"] = [1, 1, 0, 0, 0, 0, 0, 0, 0]
    assert not behavior.sustained([x], mock([x]))


def test_exactly_one_start_changes():
    x = event()
    x["targets"]["b"] = [3] * 9
    y = deepcopy(x)
    y["targets"]["b"][0] += 1
    y["targets"]["a"][1] -= 0.01
    (obs,) = behavior.matched_starts([x, y], mock([x, y]))
    assert obs["H"] == obs["observed"] and obs["change_in_start"] == -1
    assert obs["source"] == "b" and obs["target"] == "a"
    y["targets"]["a"][0] += 1
    assert not behavior.matched_starts([x, y], mock([x, y]))
