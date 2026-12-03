"""Training-only latent-state discovery and causal, exact forced rollouts."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.signal import lsim

from autoformalism.research.public_latent_equations import families, fit, forecast


def _model():
    return {
        "target": "y",
        "names": ["u", "v"],
        "drivers": ["u", "v"],
        "target_center": 4.0,
        "input_centers": [0.5, 0.7],
        "rates": [1.4, 1.4, 0.31],
        "direct_gains": [0.2, -0.11],
        "latent_gains": [-0.3, 0.9],
        "offset": 0.26,
        "latent_initials": [-0.2, 0.4],
    }


def test_irregular_grid_repeated_poles_and_shared_initials_match_independent_ode():
    model = _model()
    t = np.array([2.0, 2.06, 2.23, 2.99, 3.13, 3.24, 4.0, 4.8])
    inputs = np.column_stack((np.sin(t), np.cos(t))) - model["input_centers"]
    states = [[3.0, *model["latent_initials"]]]
    for i, h in enumerate(np.diff(t)):

        def rhs(s, yz, i=i, h=h):
            u = inputs[i] + (inputs[i + 1] - inputs[i]) * (s / h)
            y, *z = yz
            dy = -1.4 * (y - 4) + 0.26 + u @ [0.2, -0.11] + sum(z)
            dz = -np.array([1.4, 0.31]) * z + np.array([-0.3, 0.9]) * u
            return [dy, *dz]

        states.append(
            solve_ivp(rhs, (0, h), states[-1], rtol=1e-12, atol=1e-13).y[:, -1]
        )
    supplied = {"u": np.sin(t), "v": np.cos(t)}
    y = forecast(model, t, 3.0, supplied)
    np.testing.assert_allclose(y, np.asarray(states)[:, 0], atol=2e-11, rtol=0)
    supplied["v"][4:] += 20
    np.testing.assert_array_equal(y[:4], forecast(model, t, 3.0, supplied)[:4])
    with pytest.raises(ValueError, match="declared supplied"):
        forecast(model, t, 3.0, {})


def test_graph_generation_and_parameter_fit_explain_a_lag_across_events():
    assert families(["v", "u"]) == [
        (),
        ("u",),
        ("v",),
        ("u", "u"),
        ("u", "v"),
        ("v", "v"),
    ]
    t = np.linspace(0, 12, 90)
    rows = []
    for i in range(5):
        u = np.sin(t * (0.45 + 0.075 * i)) + 0.25 * np.cos(t * (0.25 + 0.11 * i))
        # Independent continuous-time state-space solver, linear input interpolation.
        _, y, _ = lsim(
            (
                np.array([[-1.3, 1.0], [0.0, -0.43]]),
                np.array([[0.25], [1.4]]),
                np.array([[1.0, 0.0]]),
                0.0,
            ),
            u,
            t,
            X0=[0.16 * i, 0.67],
        )
        rows.append(
            {"id": f"train_{i}", "time": t, "targets": {"y": y}, "supplied": {"u": u}}
        )
    fitted = fit(rows[:4], "y", ("u",), starts=2, max_nfev=35)
    direct = fit(rows[:4], "y", (), starts=2, max_nfev=35)
    assert fitted["train_nmse"] < 1e-12
    assert direct["train_nmse"] > 1e-3
    held = rows[4]
    pred = forecast(fitted, t, held["targets"]["y"][0], held["supplied"])
    np.testing.assert_allclose(pred, held["targets"]["y"], atol=3e-7)
    with pytest.raises(ValueError, match="declared"):
        fit(rows, "y", ("future",))
    with pytest.raises(ValueError, match="train_"):
        fit([rows[0] | {"id": "val_000"}], "y", ("u",))
