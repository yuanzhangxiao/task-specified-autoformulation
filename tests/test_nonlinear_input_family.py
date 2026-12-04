import json

import numpy as np
import pytest
from scipy.integrate import quad

from autoformalism.research import nonlinear_input_family as family
from autoformalism.research.public_signal_equations import _rollout


def test_generator_enumerates_unordered_pairs():
    assert family.families(["v", "u"]) == [("u", "u"), ("u", "v"), ("v", "v")]
    assert family.families([]) == []
    with pytest.raises(ValueError):
        family.families(["u", "u"])


def test_zero_product_reproduces_maximal_affine_signal_model():
    times = np.array([0.0, 0.4, 1.3, 2.0])
    inputs = np.array([[4, 2], [1, 3], [-1, 2.5], [0, 5]])
    centers = np.array([2.5, -0.5])
    coefs = np.array([1.0, 0.08, -0.8, 0.2, 1.1, -1.2])
    shifted = coefs.copy()
    shifted[0] += coefs[2:4] @ centers
    model = {
        "target": "y",
        "names": ["a", "b"],
        "drivers": ["a", "b"],
        "input_centers": centers.tolist(),
        "coefficients": [*shifted, 0.0],
    }
    actual = family.forecast(
        model, times, 5.0, dict(zip(model["names"], inputs.T, strict=True))
    )
    np.testing.assert_allclose(actual, _rollout(times, inputs, 5.0, coefs), atol=1e-12)


@pytest.mark.parametrize("feedback", [-0.6, 0.0, 0.08])
@pytest.mark.parametrize("drivers", [("u", "u"), ("u", "v")])
def test_forecast_matches_continuous_input_integral(feedback, drivers):
    t = np.array([0, 0.6, 1.7, 4.2])
    x = np.array([[0, 1], [1, -2], [-2, 1], [0, 2]], dtype=float)
    names = ["u", "v"]
    levels, shifts = np.array([0.3, 0.1]), np.array([0.9, -0.2])
    centers = np.array([0.7, -1.1])
    model = {
        "names": names,
        "drivers": drivers,
        "target": "y",
        "input_centers": centers,
        "coefficients": [-1, feedback, *levels, *shifts, -2.3],
    }

    def forcing(s, h, origin, slope):
        inputs = origin + slope * s
        product = inputs[0] * inputs[names.index(drivers[1])]
        return np.exp(feedback * (h - s)) * (
            -1 + levels @ inputs + shifts @ slope - 2.3 * product
        )

    exact = [3.0]
    for i, h in enumerate(np.diff(t)):
        origin = x[i] - centers
        slope = (x[i + 1] - x[i]) / h

        exact.append(
            np.exp(feedback * h) * exact[-1]
            + quad(forcing, 0, h, args=(h, origin, slope))[0]
        )
    supplied = dict(zip(names, x.T, strict=True))
    np.testing.assert_allclose(
        family.forecast(model, t, 3.0, supplied), exact, atol=1e-11
    )


def _example(index, label):
    t = np.linspace(0, 2.5 + index / 7, 40)
    # With u=a*t+b the exact solution of y'=0.8-0.4*u+0.7*u**2+0.2*u' is cubic.
    a, b = 0.3 + index / 4, 1 - index / 5
    u = a * t + b
    y = (
        index
        + (0.8 - 0.4 * b + 0.7 * b * b + 0.2 * a) * t
        + (-0.4 * a + 1.4 * a * b) * t**2 / 2
        + 0.7 * a * a * t**3 / 3
    )
    return {"id": label, "time": t, "supplied": {"u": u}, "targets": {"y": y}}


def test_fit_reconstructs_a_held_back_event_and_serializes():
    rows = [_example(i, f"train_{i}") for i in range(4)]
    holdout = _example(5, "val_0")
    model = json.loads(json.dumps(family.fit(rows, "y", ("u", "u")), allow_nan=False))
    assert model["input_centers"][0] == np.mean(
        np.concatenate([r["supplied"]["u"] for r in rows])
    )
    assert model["optimizer_nfev"] <= 30
    assert model["n_parameters"] == model["weak_design_rank"] == 5
    assert model["train_nmse"] < 1e-12
    pred = family.forecast(
        model, holdout["time"], holdout["targets"]["y"][0], holdout["supplied"]
    )
    np.testing.assert_allclose(pred, holdout["targets"]["y"], atol=1e-6)
    assert family.fit(rows, "y", ("u", "u"), max_nfev=0)["optimizer_nfev"] == 0
    with pytest.raises(ValueError, match="train_"):
        family.fit([*rows, holdout], "y", ("u", "u"))
    with pytest.raises(ValueError, match="two named"):
        family.fit(rows, "y", ("u", "missing"))
    with pytest.raises(ValueError, match="inventory"):
        family.forecast(model, holdout["time"], 1, {"other": np.ones(40)})
    with pytest.raises(ValueError, match="finite series"):
        family.forecast(model, holdout["time"], 1, {"u": [np.nan] * 40})
