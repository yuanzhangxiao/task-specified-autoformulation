"""Test pulse shapes, constrained selection and causal train-only forecasts."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_meal_shape_fits as shape
from tests.test_t2_meal_history_fits import _events


def test_pulse_kernel_reacts_to_prior_meal_and_infusion_only_after_onset():
    first = np.zeros((1, 300))
    first[:, 20:30] = 3
    second = np.roll(first, 80, axis=1)
    none = np.zeros_like(first)
    b1 = shape.pulse_features(first, none, 1.0)
    b2 = shape.pulse_features(second, none, 1.0)
    both = shape.pulse_features(first + second, none, 1.0)
    np.testing.assert_array_equal(both[:, :100], b1[:, :100])
    p = 2 * len(shape.ORDERS)
    np.testing.assert_allclose(both[:, :, :p], (b1 + b2)[:, :, :p], atol=1e-13)
    assert np.max(both[:, :, p:] - (b1 + b2)[:, :, p:]) > 0.01
    joined = shape.pulse_features(first, second, 1.0)
    np.testing.assert_array_equal(joined[:, :100], b1[:, :100])
    assert np.max(joined[:, 105:, -3:]) > 0.1
    np.testing.assert_array_equal(shape.pulse_features(none, second, 1.0), 0)


def test_fit_only_extrema_anchors_include_valleys_endpoint_and_respect_no_meal():
    _, rest, meal = _events()
    t = np.asarray(rest["time"])
    peaks = 20 * np.exp(-(((t - 40) / 5) ** 2)) + 30 * np.exp(-(((t - 70) / 5) ** 2))
    loss = shape._ShapeLoss.from_fit([rest, meal], np.stack([peaks, peaks]))
    rows, j = loss.anchors
    assert set(rows) == {1} and {40, 70, 150}.issubset(j)
    assert any(40 < k < 70 for k in j)
    assert not loss.values(np.zeros((2, 151))).any()


def test_pulse_analytic_sensitivities_include_insulin_action_and_disposal():
    parent, rest, meal = _events()
    system = shape._System.build(parent, [rest, meal])
    scales = np.maximum(0.02, system.features.std(axis=(0, 1)))
    x = np.linspace(-0.012, 0.015, len(scales) + len(shape.D_INDEX))
    _, ji, ju = system.curves(x, scales, jac=True)
    for index in (0, 8, 13, len(scales), len(x) - 1):
        d = 1e-6 * np.eye(len(x))[index]
        plus, minus = [system.curves(x + s * d, scales) for s in (1, -1)]
        for k, jac in (("I", ji), ("U", ju)):
            np.testing.assert_allclose(
                (plus[k] - minus[k]) / 2e-6, jac[..., index], rtol=1e-5, atol=1e-6
            )


@pytest.mark.parametrize("name", shape.FAMILIES)
def test_preserve_nonmeal_parent_guard_initials_budget_and_no_target_leak(name):
    parent, rest, meal = _events()
    ep = shape.fit(parent, [rest, meal], name, budget=12)
    assert ep["qualified"] and 1 <= ep["nfev"] <= 12
    ref = {
        r["trajectory_id"]: shape.history.sequence.predict(parent, r)
        for r in (rest, meal)
    }
    values = {r["trajectory_id"]: shape.predict(ep, r) for r in (rest, meal)}
    for k in ("Gp", "I", "U"):
        np.testing.assert_allclose(values["train_rest"][k], ref["train_rest"][k])
        assert values["train_meal"][k][0] == ref["train_meal"][k][0]
        assert np.min(values["train_meal"][k]) >= 0
        if name == "protected_pulse_history":

            def rmse(p, k=k):
                return (
                    np.mean(
                        [
                            np.mean(
                                (p[r["trajectory_id"]][k][1:] - r["targets"][k][1:])
                                ** 2
                            )
                            for r in (rest, meal)
                        ]
                    )
                    ** 0.5
                )

            assert rmse(values) <= rmse(ref) + 1e-10
    other = deepcopy(meal)
    for arr in other["targets"].values():
        arr[1:] = np.nan
    for k, a in shape.predict(ep, other).items():
        np.testing.assert_equal(a, values["train_meal"][k])


def test_bad_fit_inputs_and_one_evaluation_replays_parent():
    p, r, _ = _events()
    arm = shape.FAMILIES[-1]
    with pytest.raises(ValueError, match="training"):
        shape.fit(p, [r | {"trajectory_id": "val_000"}], arm)
    with pytest.raises(ValueError, match="budget"):
        shape.fit(p, [r], arm, budget=False)
    with pytest.raises(ValueError, match="Unknown"):
        shape.fit(p, [r], "unknown")
    with pytest.raises(ValueError, match="nonnegative"):
        shape.pulse_features(np.zeros((1, 10)), np.zeros((1, 11)), 1)
    ep = shape.fit(p, [r], arm, budget=1)
    assert ep["exact_parent_returned"] and ep["nfev"] == 1
    with pytest.raises(ValueError, match="coefficients"):
        shape.predict(ep | {"coefficients": [0]}, r)


def test_slow_recovery_contains_exact_previous_model_and_costs_both_stages():
    parent, rest, meal = _events()
    slow = shape._System.build(parent, [rest, meal], recovery=True)
    regular = shape._System.build(parent, [rest, meal])
    n = regular.features.shape[-1]
    assert slow.features.shape[-1] == n + 6
    np.testing.assert_array_equal(slow.features[..., :n], regular.features)
    scales = np.maximum(0.02, slow.features.std(axis=(0, 1)))
    z = np.linspace(-0.1, 0.1, n + len(regular.disposal_indices))
    extended = np.r_[z[:n], np.zeros(6), z[n:], np.zeros(3)]
    base = regular.curves(z, scales[:n])
    for k, v in slow.curves(extended, scales).items():
        np.testing.assert_allclose(v, base[k], atol=1e-12)
    ep = shape.fit(parent, [rest, meal], "protected_pulse_recovery", budget=5)
    assert 0 < ep["warm_nfev"] <= 2
    assert ep["warm_nfev"] + ep["recovery_nfev"] == ep["nfev"] <= 5
