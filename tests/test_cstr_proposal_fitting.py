"""Parameter restrictions, numerical integration, and training/forecast separation."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import cstr_proposal_fitting as engine


def _model(variant, theta=1200, h=2.0):
    return {
        "variant": variant,
        "coefficients": dict(
            zip(engine.COEFFICIENTS, (0.3, 0.1, h, theta, 350), strict=True)
        ),
    }


def _data():
    t = np.r_[0.0, np.cumsum(np.linspace(0.01, 0.08, 55))]
    return t, {"Tf": 355 + t, "Tj": 345 - t, "C": 1 + 0.1 * t}


@pytest.mark.parametrize("h", [-2.0, 2.0])
def test_arrhenius_rollout_agrees_with_adaptive_solver(h):
    t, u = _data()
    model = _model("arrhenius_positive" if h > 0 else "arrhenius_negative", h=h)

    def rhs(s, z):
        tf, j, c = (np.interp(s, t, u[n]) for n in engine.CHANNELS)
        return 0.3 * (tf - z) + 0.1 * (j - z) + h * c * np.exp(1200 * (1 / 350 - 1 / z))

    expected = solve_ivp(
        rhs, (t[0], t[-1]), [342], t_eval=t, method="DOP853", atol=1e-13, rtol=1e-11
    )
    actual = engine.forecast(model, t, 342, u)
    np.testing.assert_allclose(actual, expected.y[0], atol=2e-8, rtol=0)
    changed = {k: v.copy() for k, v in u.items()}
    changed["C"][29:] += 1
    revised = engine.forecast(model, t, 342, changed)
    np.testing.assert_array_equal(actual[:29], revised[:29])


def test_initial_only_has_constant_slope_and_public_event_initial():
    t, u = _data()
    model = _model("initial_arrhenius_positive")
    for z in [335.0, 350.0]:
        expected = (
            0.3 * (355 - z) + 0.1 * (345 - z) + 2 * np.exp(1200 * (1 / 350 - 1 / z))
        )
        actual = engine.forecast(model, t, z, u)
        np.testing.assert_allclose(actual, z + t * expected)
    with pytest.raises(ValueError, match="target"):
        engine.forecast(model, t, 350, u | {"T": np.ones_like(t)})


def test_fit_shared_signed_gain_retains_a_negative_effect():
    t, u = _data()
    rows = []
    for i in range(4):
        z = 342 + 4 * i
        ui = u | {"Tf": u["Tf"] + i, "Tj": u["Tj"] - 2 * i, "C": u["C"] * (i + 1)}
        y = engine.forecast(_model("linear_signed", 0, -2), t, z, ui)
        rows.append(
            {"id": f"train_{i}", "targets": {"T": y}, "supplied": ui, "time": t}
        )
    fitted = engine.fit("linear_signed", rows, max_nfev=15)
    assert fitted["coefficients"]["heat_at_reference"] == pytest.approx(-2.0, rel=1e-5)
    assert fitted["train_nmse"] < 1e-10
    assert all(s["nfev"] <= 15 for s in fitted["starts"])
    with pytest.raises(ValueError, match="training"):
        engine.fit("linear_positive", [rows[0] | {"id": "val_001"}])
