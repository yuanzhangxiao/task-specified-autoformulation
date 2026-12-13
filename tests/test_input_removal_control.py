"""Input omission controls preserve the reference trajectory and fitted values."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_removal_control import remove_driver


def _model():
    return {
        "evidence": {"coordinate": "z", "memory_drivers": {"m": "u"}},
        "graph": {
            "variable_types": {
                "y": "algebraic",
                "z": "differential",
                "m": "differential",
            },
            "sources": {"y": ["u", "z"], "z": ["m", "u", "u2", "y"], "m": ["m", "u"]},
            "initializers": {
                "z": {
                    "mode": "map",
                    "public_initials": ["u", "y"],
                    "state_initials": [],
                },
                "m": {"mode": "map", "public_initials": ["u"], "state_initials": ["z"]},
            },
        },
        "formula": {
            "equations": {
                "y": "z+k*u",
                "z": "b*(u-3.0)+u2-y+m",
                "m": "c*(u-3.0)*(u-3.0)-m",
            },
            "initializers": {"z": "y-k*u", "m": "u+state0_z"},
            "parameters": {"k": 1.0, "b": 1.0, "c": 1.0},
        },
    }


PARAMETERS = {"k": 2.0, "b": -0.5, "c": 0.23}


def _simulate(spec, values, drive):
    row = {
        "trajectory_id": "train_1",
        "time": [0, 1, 2],
        "inputs": {"u": drive, "u2": [1, 2, 1]},
        "targets": {"y": [4, 1, 2]},
        "auxiliaries": {},
        "covariates": {},
    }
    model = solver._Rollout(spec["graph"], spec["formula"], ["y"], 4)
    (event,) = solver._rows([row], "train")
    (result,) = model.run([model.record(event)], [values[n] for n in model.parameters])
    return result


def test_coordinate_initial_memory_and_all_target_predictions_are_preserved():
    spec = _model()
    prior = deepcopy(spec)
    child = remove_driver(spec, {"parameters": PARAMETERS}, "u", 3.0)
    assert spec == prior
    assert child["evidence"] == spec["evidence"]
    assert child["formula"]["parameters"] == {"k": 2.0}
    assert child["graph"]["sources"] == {"y": ["z"], "z": ["m", "u2", "y"], "m": ["m"]}
    rules = child["graph"]["initializers"]
    assert rules["z"]["public_initials"] == ["y"]
    assert rules["m"]["public_initials"] == []
    assert rules["m"]["state_initials"] == ["z"]
    before = _simulate(spec, PARAMETERS, [3, 3, 3])
    after = _simulate(child, child["formula"]["parameters"], [5, 2, 1])
    for x, y in zip(before, after, strict=True):
        np.testing.assert_array_equal(x, y)


def test_literal_initial_reading_and_negative_power_base():
    spec = _model()
    spec["graph"]["initializers"]["m"] = {"mode": "observed_initial", "channel": "u"}
    del spec["formula"]["initializers"]["m"]
    spec["formula"]["equations"]["m"] = "c*u**2-m"
    child = remove_driver(spec, {"parameters": PARAMETERS}, "u", -2)
    assert child["graph"]["initializers"]["m"]["mode"] == "map"
    assert child["formula"]["initializers"]["m"] == "-2.0"
    for x, y in zip(
        _simulate(spec, PARAMETERS, [-2] * 3),
        _simulate(child, child["formula"]["parameters"], [1, 2, 3]),
        strict=True,
    ):
        np.testing.assert_array_equal(x, y)


def test_zero_removes_unused_gain_and_respects_shared_parameter():
    spec = _model()
    spec["formula"]["equations"]["z"] = "b*u+u2-y+m"
    spec["formula"]["equations"]["m"] = "c*u-m+b"
    child = remove_driver(spec, {"parameters": PARAMETERS}, "u", 0)
    assert child["formula"]["parameters"] == {"b": -0.5}
    assert child["graph"]["sources"]["z"] == ["m", "u2", "y"]


@pytest.mark.parametrize("baseline", [True, float("nan"), float("inf"), 1e13])
def test_illegal_levels(baseline):
    with pytest.raises(ValueError, match="baseline"):
        remove_driver(_model(), {"parameters": PARAMETERS}, "u", baseline)


@pytest.mark.parametrize("driver", ["y", "m", "k", "abs", "unknown", "t"])
def test_missing_or_generated_driver_is_not_an_omission(driver):
    with pytest.raises(ValueError, match="supplied driver"):
        remove_driver(_model(), {"parameters": PARAMETERS}, driver, 0)


def test_bad_fit_drift_unsafe_syntax_and_unknown_denominator_are_rejected():
    spec = _model()
    with pytest.raises(ValueError, match="inventory"):
        remove_driver(spec, {"parameters": {"c": 1}}, "u", 0)
    spec["formula"]["equations"]["m"] = "arbitrary(c,u)-m"
    with pytest.raises(ValueError, match="UNSUPPORTED_FUNCTION"):
        remove_driver(spec, {"parameters": PARAMETERS}, "u", 0)
    spec["formula"]["equations"]["m"] = "c/u-m"
    with pytest.raises(ValueError, match="denominator"):
        remove_driver(spec, {"parameters": PARAMETERS}, "u", 0)
