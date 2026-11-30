"""Check basal calibration, ODE semantics, public-forecast boundaries and budget."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_basal_equilibrium_fits as engine
from scripts import t2_meal_revision_fits as parent


def fasting_event(index=0, level=18.0):
    t = np.arange(0, 151, 2.5)
    zero = np.zeros_like(t)
    return {
        "trajectory_id": f"train_{index:03}",
        "time": t,
        "inputs": {engine.MEAL: zero.copy(), engine.INFUSION: zero.copy()},
        "auxiliaries": {"Gt": zero + 110, "EGP": zero + 1.4, "Uii": zero + 1},
        "targets": {"Gp": zero + 150, "I": zero + level, "U": zero + 3},
    }


def test_equal_event_basal_calibration_filters_schedules_and_uses_entire_final_hour():
    controls = [fasting_event(i, 10 * (i + 1)) for i in range(3)]
    t = controls[1]["time"]
    controls[1]["targets"]["I"] = t / 10
    # Final window [90,150] mean is 12, so median of (10,12,30) is 12.
    meal, bolus = fasting_event(3, 500), fasting_event(4, 500)
    meal["inputs"][engine.MEAL][1] = bolus["inputs"][engine.INFUSION][2] = 0.5
    result = engine.fasting_calibration([*controls, meal, bolus])
    assert result["event_means"] == {
        "train_000": 10.0,
        "train_001": 12.0,
        "train_002": 30.0,
    }
    assert result["basal_level"] == 12.0
    # On an irregular grid the left edge at 90 min must be interpolated.
    controls[1]["time"] = t**2 / 150
    controls[1]["targets"]["I"] = controls[1]["time"] / 10
    assert engine.fasting_calibration([controls[1]])["basal_level"] == pytest.approx(12)


def test_subbasal_constant_drive_relaxes_to_fitted_level_and_propagates_to_disposal():
    row = fasting_event()
    endpoint = engine.fit([row], "basal", 0, 1)
    endpoint["parameters"].update(i_offset=-30, i_egp=0, i_meal=0, i_glucose=0)
    released = deepcopy(row)
    released["targets"] = {"I": [8], "Gp": [150]}
    y = engine.predict(endpoint, released)
    tau = np.exp(endpoint["parameters"]["log_tau_insulin"])
    np.testing.assert_allclose(y["I"], 18 + (8 - 18) * np.exp(-row["time"] / tau))
    assert y["I"][0] == 8
    assert np.min(y["U"]) >= 1
    released["targets"]["I"] = [18]
    np.testing.assert_allclose(engine.predict(endpoint, released)["I"], 18.0)


def test_basal_and_original_agree_above_floor_and_on_exact_parent_control():
    row = fasting_event()
    old = parent.fit([row], "recovery", 0, 2)
    assert old == engine.fit([row], "recovery", 0, 2)
    candidate = engine.fit([row], "basal", 0, 2)
    old["parameters"]["i_offset"] = 5.0
    candidate["parameters"] = old["parameters"]
    for k, v in parent.predict(old, row).items():
        np.testing.assert_allclose(engine.predict(candidate, row)[k], v, atol=1e-12)
    # Basal mean shifting must preserve centering even in the downstream action.
    old["parameters"]["i_offset"] = -8
    assert engine.predict(candidate, row)["U"][-1] >= parent.predict(old, row)["U"][-1]


def test_invalid_controls_or_mismatched_formula_fail():
    row = fasting_event()
    with pytest.raises(ValueError, match="duplicate"):
        engine.fasting_calibration([row, row])
    with pytest.raises(ValueError, match="training"):
        engine.fit([row | {"trajectory_id": "invalid"}], "basal", 0, 1)
    endpoint = engine.fit([row], "basal", 0, 1)
    with pytest.raises(ValueError, match="parameter vector"):
        engine.predict(endpoint | {"parameters": {}}, row)
    row["inputs"][engine.INFUSION][0] = 1
    with pytest.raises(ValueError, match="at least one fasting"):
        engine.fit([row], "basal", 0, 1)
    with pytest.raises(ValueError, match="Unknown family"):
        engine.equations("surrogate")


def test_basal_fit_has_same_budget_parameter_count_and_deterministic_resume():
    rows = [fasting_event(0, 18), fasting_event(1, 21)]
    run = engine.fit(rows, "basal", 2, 23)
    assert run == engine.fit(rows, "basal", 2, 23)
    assert run["nfev"] == run["budget"] == 23
    assert run["basal_level"] == pytest.approx(19.5)
    assert set(run["parameters"]) == set(parent.parameter_spec("recovery"))
    assert "max(B," in engine.equations("basal")["differential"]["I"]
