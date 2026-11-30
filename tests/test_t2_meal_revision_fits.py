"""Check public-target forecasting, the shared meal family grammar and fit limits."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_meal_revision_fits as engine


def event(number=0):
    t = np.arange(41, dtype=float)
    pulse = np.maximum(1 - np.abs(t - 8) / 4, 0)
    return {
        "trajectory_id": f"train_{number:03}",
        "time": t.tolist(),
        "inputs": {engine.MEAL: 8 * pulse, engine.INFUSION: t * 0},
        "auxiliaries": {"Uii": 1 + t * 0, "Gt": 100 + 10 * pulse, "EGP": 2 - pulse},
        "targets": {"Gp": 150 + 20 * pulse, "I": 10 + 10 * pulse, "U": 3 + pulse},
    }


def test_analytic_first_order_filter_on_ramp():
    times = np.arange(201) / 2
    initial = np.array([2.0, 4.0])
    slopes = np.array([0.5, -0.2])
    drive = slopes[:, None] * times
    tau = 6.0
    curve = engine._lag(drive, initial, tau, 0.5)
    exact = slopes[:, None] * (times - tau + tau * np.exp(-times / tau)) + initial[
        :, None
    ] * np.exp(-times / tau)
    np.testing.assert_allclose(curve, exact, atol=1e-12)


@pytest.mark.parametrize("family", engine.FAMILIES)
def test_forecast_uses_only_available_targets_and_preserves_balance(family):
    row = event()
    endpoint = engine.fit([row], family, 0, 2)
    assert endpoint["qualified"] and endpoint["nfev"] == 2
    original = engine.predict(endpoint, row)
    alternate = deepcopy(row)
    alternate["targets"] = {
        k: [v[0]] for k, v in row["targets"].items() if k in {"Gp", "I"}
    }
    curves = engine.predict(endpoint, alternate)
    for name, value in curves.items():
        np.testing.assert_allclose(value, original[name])
        assert value.min() >= 0.0
    for name in ("Gp", "I"):
        assert curves[name][0] == pytest.approx(row["targets"][name][0])
    assert np.all(curves["U"] >= row["auxiliaries"]["Uii"])
    # Changed future supplied inputs influence only the future solution.
    alternate["inputs"][engine.MEAL][20:] = 2.0
    new = engine.predict(endpoint, alternate)["Gp"]
    np.testing.assert_allclose(new[:20], original["Gp"][:20])
    assert new[-1] > original["Gp"][-1]


def test_delayed_meal_filters_move_isolated_insulin_peak_later():
    row = event()
    peaks = []
    for family in ("parent", "delay", "delay2"):
        endpoint = engine.fit([row], family, 0, 1)
        endpoint["parameters"].update(
            i_egp=0.0, i_meal=3.0, log_tau_meal=np.log(5.0), log_tau_insulin=np.log(5.0)
        )
        peaks.append(np.argmax(engine.predict(endpoint, row)["I"]))
    assert peaks[0] < peaks[1] < peaks[2]


def test_actual_budget_and_deterministic_starts():
    r = event()
    first = engine.fit([r], "recovery", 1, 15)
    assert first == engine.fit([r], "recovery", 1, 15)
    assert first["parameters"] != engine.fit([r], "recovery", 2, 15)["parameters"]
    assert first["nfev"] == first["budget"]
    assert len(first["parameters"]) == 17


def test_rejects_wrong_split_unknown_family_and_invalid_time_grid():
    r = event()
    with pytest.raises(ValueError, match="family"):
        engine.fit([r], "oracle", 0, 2)
    r["time"][2] += 0.5
    with pytest.raises(ValueError, match="equally spaced"):
        engine.fit([r], "parent", 0, 3)
    r["trajectory_id"] = "validation_099"
    with pytest.raises(ValueError, match="training events"):
        engine.fit([r], "parent", 0, 3)
