"""Check a command as a model input even in the absence of matched outcomes."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import commands


def _requests():
    return [
        {
            "initial": {"y": 2.0 + i},
            "time": [0, 1, 2],
            "auxiliaries": {"observed": [0, i, i]},
            "inputs": {"drive": [0, i * 2, 0], "unrelated": [0, i, 0]},
            "covariates": {"k": 2 + i},
        }
        for i in range(3)
    ]


def _predict(x):
    assert set(x) == {"initial", "time", "inputs", "covariates", "auxiliaries"}
    return {
        "predicted": {"y": [x["initial"]["y"] + z for z in x["inputs"]["drive"]]},
        "gap": 1e-6,
        "fallback": False,
        "design": content_hash(x),
    }


def _audit(requests, model=_predict):
    declarations = {
        "channels": [
            {"name": "drive", "role": "external_inputs", "use": "required"},
            {"name": "unrelated", "role": "external_inputs", "use": "excluded"},
            {"name": "y", "role": "targets"},
        ]
    }
    return commands.audit(requests, ["A", "B", "C"], declarations, {"y": 2.0}, model)


def test_change_requested_input_only_with_distinct_initials():
    schedules = _requests()
    prior = deepcopy(schedules)
    drive, unrelated = _audit(schedules)
    assert schedules == prior
    assert drive["status"] == "exceeds_grid_gap"
    assert unrelated["status"] == "identical"
    forward, reverse = drive["contexts"]
    assert (forward["base"], forward["donor"]) == ("A", "C")
    assert forward["effects"]["y"]["max_sd"] == 2.0
    assert reverse["effects"]["y"]["signed"] == -forward["effects"]["y"]["signed"]
    swapped = commands.substitute(schedules[0], schedules[2], "drive")
    assert swapped == schedules[0] | {
        "inputs": schedules[0]["inputs"] | {"drive": [0, 4, 0]}
    }


def test_no_compatible_pair_kept_separate_from_a_zero_effect():
    schedules = _requests()
    for i, q in enumerate(schedules):
        q["inputs"]["drive"][0] = i
    drive, _ = _audit(schedules)
    assert drive["status"] == "no_compatible_pair"
    a, b, _ = schedules
    with pytest.raises(ValueError, match="common start"):
        commands.substitute(a, b, "drive")
    with pytest.raises(ValueError, match="requests"):
        commands.substitute(a | {"targets": {}}, b, "unrelated")


def test_small_or_failed_effects_are_explicit():
    base = {"fallback": False, "gap": 1e-7, "predicted": {"y": [1, 2]}}

    def measure(other):
        return commands.measure(base, base | other, {"y": 1.0})

    assert measure({"fallback": True})["status"] == "numerical_fallback"
    assert measure({"predicted": {"y": [1, 2.00000001]}})["status"] == "within_grid_gap"
    with pytest.raises(ValueError, match="initial"):
        measure({"predicted": {"y": [2, 1]}})
    with pytest.raises(ValueError, match="receipt"):
        _audit(_requests(), lambda x: _predict(x) | {"design": "invalid"})
