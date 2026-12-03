"""Independent replay, strict forecast inputs, and weak component diagnostics."""

import numpy as np
import pytest

from scripts.audit_public_latent_fit import independent_forecast, training_sensitivity


def test_analytic_scalar_replay_with_zero_latents():
    model = {
        "target": "y",
        "names": ["u"],
        "drivers": [],
        "rates": [0.4],
        "target_center": 3,
        "input_centers": [0],
        "offset": 0.2,
        "direct_gains": [0.5],
        "latent_gains": [],
        "latent_initials": [],
    }
    t = np.array([0.0, 0.1, 0.5, 0.62, 0.99, 1.1, 3.2])
    u = {"u": t**0}
    steady = 3 + (0.2 + 0.5) / 0.4
    expected = steady + (0.9 - steady) * np.exp(-0.4 * t)
    np.testing.assert_allclose(
        independent_forecast(model, t, 0.9, u), expected, atol=2e-11, rtol=0
    )
    with pytest.raises(ValueError, match="exogenous"):
        independent_forecast(model, t, 0.9, {"y": expected})


def test_rank_bulk_does_not_hide_disconnected_channel():
    model = {
        "target": "y",
        "names": ["u"],
        "drivers": ["u"],
        "rates": [1.0, 0.3],
        "target_center": 1.0,
        "input_centers": [0],
        "direct_gains": [0.0],
        "offset": 0.5,
        "latent_gains": [2.0],
        "latent_initials": [0.0],
    }
    t = np.linspace(0, 4, 21)
    row = {
        "time": t,
        "targets": {"y": np.ones_like(t)},
        "supplied": {"u": np.zeros_like(t)},
    }
    result = training_sensitivity(model, {"train_000": row})
    assert result["components"][0]["removal_no_refit"]["both"]["max_abs_change"] == 0.0
    assert result["jacobian"]["rank"] < len(result["jacobian"]["parameters"])
    with pytest.raises(ValueError, match="training"):
        training_sensitivity(model, {"val_000": row})
