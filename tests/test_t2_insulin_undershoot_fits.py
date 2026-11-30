"""Independent checks of the low-glucose revision and matched fitting contract."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts import t2_basal_equilibrium_fits as control
from scripts import t2_insulin_undershoot_fits as engine


def fasting_event(index=0):
    time = np.arange(151, dtype=float)
    zero = np.zeros_like(time)
    return {
        "trajectory_id": f"train_{index:03}",
        "time": time,
        "inputs": {engine.MEAL: zero.copy(), engine.INFUSION: zero.copy()},
        "auxiliaries": {"Gt": zero + 110, "EGP": zero + 1.4, "Uii": zero + 1},
        "targets": {"Gp": zero + 150, "I": zero + 18, "U": zero + 3},
    }


def test_fasting_glucose_uses_same_controls_and_interpolated_final_hour():
    control1, control2, meal = [fasting_event(i) for i in range(3)]
    control1["time"] = control1["time"] ** 2 / 150
    control1["targets"]["Gp"] = 100 + control1["time"]
    control2["targets"]["Gp"][:] = 200
    meal["inputs"][engine.MEAL][0] = 1
    meal["targets"]["Gp"][:] = 10_000
    insulin, gp = engine.fasting_references([meal, control1, control2])
    assert (
        set(insulin["event_means"])
        == set(gp["event_means"])
        == {"train_000", "train_001"}
    )
    assert insulin["basal_level"] == 18
    assert gp["fasting_glucose"] == pytest.approx(210)
    with pytest.raises(ValueError, match="training"):
        engine.fasting_references([control1 | {"trajectory_id": "validation_001"}])
    with pytest.raises(ValueError, match="at least one fasting"):
        engine.fasting_references([meal])


@pytest.mark.parametrize("start", [0, 1, 2])
def test_zero_suppression_nests_parent_and_starts_match_on_all_shared_coordinates(
    start,
):
    row = fasting_event()
    basal = control.fit([row], "basal", start, 1)
    assert engine.fit([row], "basal", start, 1) == basal
    child = engine.fit([row], "glucose_suppression", start, 1)
    parameters = child["parameters"].copy()
    assert parameters.pop("suppression_gain") == 1
    assert parameters == basal["parameters"]
    child["parameters"]["suppression_gain"] = 0
    row["targets"]["Gp"][0] = 130
    expected, actual = control.predict(basal, row), engine.predict(child, row)
    for name in engine.TARGETS:
        np.testing.assert_allclose(actual[name], expected[name], atol=2e-12)


def test_causal_undershoot_recovers_and_matches_independent_solver():
    row = fasting_event()
    endpoint = engine.fit([row], "glucose_suppression", 0, 1)
    endpoint["parameters"].update(
        i_offset=-8, i_egp=0, i_glucose=0, log_tau_insulin=np.log(7)
    )
    # Plasma glucose recovers from a low initial value toward its reference. The
    # stimulated drive is 10 while basal insulin is 18; the lower envelope can move.
    projected = row | {"targets": {"Gp": [145], "I": [18]}}
    forecast = engine.predict(endpoint, projected, substeps=8)
    assert np.argmin(forecast["I"]) > 0
    assert forecast["I"].min() < 12 and abs(forecast["I"][-1] - 18) < 0.4
    assert np.min(forecast["U"]) >= 1
    reference = solve_ivp(
        lambda t, y: [(max(10, 18 * np.exp(-5 * np.exp(-t / 25))) - y[0]) / 7],
        (0, 150),
        [18],
        t_eval=row["time"],
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(forecast["I"], reference.y[0], atol=2e-4)
    # Future observations cannot drive predicted suppression.
    poisoned = deepcopy(row)
    poisoned["targets"]["Gp"][0] = 145
    for name in engine.TARGETS:
        poisoned["targets"][name][1:] = np.nan
    available = engine.predict(endpoint, poisoned, substeps=8)
    for name in engine.TARGETS:
        np.testing.assert_array_equal(available[name], forecast[name])
    at_rest = engine.predict(endpoint, row)
    np.testing.assert_allclose(at_rest["I"], 18, atol=1e-10)


def test_budget_export_and_invalid_vectors():
    row = fasting_event()
    endpoint = engine.fit([row], "glucose_suppression", 1, 7)
    assert endpoint == engine.fit([row], "glucose_suppression", 1, 7)
    assert endpoint["nfev"] == endpoint["budget"] == 7
    equations = engine.equations("glucose_suppression")
    assert "max(B_G," in equations["differential"]["I"]
    assert "Gstar-Gp" in equations["definitions"]["B_G"]
    assert "B_G" not in engine.equations("basal")["definitions"]
    for gain in (-1, np.nan, 31):
        invalid = endpoint | {
            "parameters": endpoint["parameters"] | {"suppression_gain": gain}
        }
        with pytest.raises(ValueError, match="suppression gain"):
            engine.predict(invalid, row)
    with pytest.raises(ValueError, match="parameter vector"):
        engine.predict(endpoint | {"parameters": {}}, row)
    with pytest.raises(ValueError, match="nonnegative fasting"):
        engine.predict(endpoint | {"fasting_glucose": -2}, row)
    with pytest.raises(ValueError, match="Unknown family"):
        engine.equations("other")
