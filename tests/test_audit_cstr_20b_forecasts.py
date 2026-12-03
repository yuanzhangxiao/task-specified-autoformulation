"""Exercise exact literal equations, independent propagation, and structural bounds."""

import numpy as np
import pytest

from scripts.audit_cstr_20b_forecasts import INITIAL, error_floors, replay


def model(variant, heat=2):
    return {
        "variant": variant,
        "coefficients": {
            "feed": 1,
            "jacket": 1,
            "heat_at_reference": heat,
            "activation_temperature": 0,
            "reference_temperature": 300,
        },
    }


def event():
    return {
        "time": [0, 0.5, 1.0, 2.0],
        "initial": 299.0,
        "supplied": {
            "Tf": [300.0] * 4,
            "Tj": [300.0] * 4,
            "C": [1] * 4,
        },
    }


def test_replay_constant_forcing_and_different_interpretations():
    x = event()
    t = np.asarray(x["time"])
    expected = 301 + (299 - 301) * np.exp(-2 * t)
    np.testing.assert_allclose(
        replay(model("arrhenius_positive"), **x), expected, rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(replay(model(INITIAL), **x), 299 + 4 * t)
    x["supplied"]["C"][1:] = [10, 34, 56]
    np.testing.assert_allclose(replay(model(INITIAL), **x), 299 + 4 * t)


def test_bound_uses_only_prior_surrounding_temperatures():
    x = event()
    x["supplied"]["Tj"] = [300, 300, 300, 303]
    f = error_floors(x, [299, 303, 301, 304], 2)
    assert f["arrhenius_negative"]["nmse_floor"] == pytest.approx(11 / 16)
    assert f["arrhenius_negative"]["time"] == 0.5
    assert f["arrhenius_negative"]["peak_violation_K"] == 3
    exact = error_floors(x, [299, 300, 301, 303], 2)
    assert exact[INITIAL]["rmse_floor_K"] == 0
    x["supplied"]["C"][0] = -0.1
    with pytest.raises(ValueError, match="nonnegative"):
        error_floors(x, [299, 300, 301, 303], 2)


def test_same_initial_values_force_the_same_slope_across_events():
    from scripts.audit_cstr_20b_forecasts import shared_initial_bound

    rows = {}
    for i, slope in enumerate((1, -1)):
        x = event()
        y = np.array(x["time"]) * slope + x["initial"]
        rows[str(i)] = {
            "time": x["time"],
            "targets": {"T": y},
            "supplied": x["supplied"],
        }
    result = shared_initial_bound(rows, 1)
    assert len(result["groups"]) == 1 and result["groups"][0]["oracle_slope"] == 0
    assert result["mean_nmse_floor"] == 1.3125
