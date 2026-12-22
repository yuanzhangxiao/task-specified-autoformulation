"""Independent replay can distinguish severe cancellation from model error."""

import numpy as np
import pytest

from scripts.open_expansion import verify
from scripts.shape_arguments import precision


def test_compensating_logarithm_and_gain():
    model = {
        "beta": [0, 0, 0, 1e16],
        "terms": [
            {
                "family": "log(1+(A*X)**2)",
                "theta": [1e-8],
                "arguments": ["u", "v"],
                "scales": [1.0, 1.0],
            }
        ],
    }
    assert np.log(1 + (1e-8 * np.tanh(1.0)) ** 2) == 0
    expected = np.log1p((1e-8 * np.tanh(1.0)) ** 2) * 1e16
    assert precision.forcing(model)(1, -1) == pytest.approx(expected, abs=1e-15)


def test_checked_rk4_replay_agrees_with_smooth_control():
    model = {
        "beta": [0.2, -0.5, 0.1, 0.4],
        "terms": [
            {
                "family": "C*tanh(A*X+B*Y)",
                "theta": [2, 0.3, -2],
                "arguments": ["v", "u"],
                "scales": [1.4, 0.8],
                "center": -0.7,
            }
        ],
    }
    t = np.arange(16) / 8
    u, v = np.cos([t]), np.sin([t])
    raw = {"time": t, "u": u, "v": v, "observed": np.ones_like(u)}
    np.testing.assert_allclose(
        precision.refined(raw, model),
        verify.rk4(t, u, v, np.ones(1), model),
        atol=1e-14,
        rtol=0,
    )
    with pytest.raises(ValueError):
        precision.refined(raw, model, 0)
