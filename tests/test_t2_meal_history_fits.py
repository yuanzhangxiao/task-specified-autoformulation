"""Verify causal conditional meal responses and their joint fitting derivatives."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_insulin_undershoot_fits as engine
from scripts import t2_meal_history_fits as h


def _events():
    time = np.arange(151.0)
    zero = np.zeros_like(time)
    rest = {
        "trajectory_id": "train_rest",
        "time": time,
        "inputs": {engine.MEAL: zero.copy(), engine.INFUSION: zero.copy()},
        "auxiliaries": {"Gt": zero + 110, "Uii": zero + 1, "EGP": zero + 1.4},
        "targets": {"Gp": zero + 150, "I": zero + 18, "U": zero + 3},
    }
    meal = deepcopy(rest)
    meal["trajectory_id"] = "train_meal"
    meal["inputs"][engine.MEAL][10:16] = [0.1, 0.7, 1, 1, 0.7, 0.1]
    meal["inputs"][engine.MEAL][55:61] = [0.1, 0.2, 0.9, 0.9, 0.2, 0.1]
    # Keep positive disposal on the differentiability test grid.
    parent = engine.fit([rest, meal], "glucose_suppression", 0, 1, substeps=2)
    parent["parameters"].update(i_meal=0.1, i_glucose=0.3, d_action=1, d_offset=1)
    seq = {"parent": parent, "choice": None, "calibration": None}
    return seq, rest, meal


def test_history_interactions_begin_causally_and_break_superposition():
    rate = np.zeros((1, 241))
    rate[:, 10:20] = 1
    second = np.roll(rate, 75, axis=1)
    a, g = h.meal_basis(rate, 0.5, "history_interaction")
    b, _ = h.meal_basis(second, 0.5, "history_interaction")
    combo, gg = h.meal_basis(rate + second, 0.5, "history_interaction")
    np.testing.assert_array_equal(a[:, :85], combo[:, :85])
    np.testing.assert_array_equal(g[:, :85], gg[:, :85])
    np.testing.assert_allclose(combo[:, :, :4], (a + b)[:, :, :4], atol=1e-14)
    assert np.max(combo[:, :, 4:] - (a + b)[:, :, 4:]) > 1e-4


@pytest.mark.parametrize("family", h.FAMILIES)
def test_zero_edit_replays_full_parent_without_future_targets(family):
    ep, rest, meal = _events()
    ep["calibration"] = {
        "level": 18,
        "target_scale": 5,
        "references": {"Gt": 100},
        "source_scales": {"Gt": 10},
    }
    ep["choice"] = {
        "target": "I",
        "revision": {"kind": "pulse", "source": "Gt", "direction": 1},
        "gain": 1,
        "tau": 4,
    }
    fit = h.fit(ep, [rest, meal], family)
    assert fit["qualified"] and 1 <= fit["nfev"] <= h.BUDGET
    null = fit | {"coefficients": np.zeros_like(fit["coefficients"]).tolist()}
    for row in (rest, meal):
        ref = h.sequence.predict(ep, row)
        for target, values in h.predict(null, row).items():
            np.testing.assert_allclose(values, ref[target], atol=2e-12)
    changed = h.predict(fit, meal)
    for name, values in h.predict(fit, rest).items():
        np.testing.assert_allclose(
            values, h.sequence.predict(ep, rest)[name], atol=2e-12
        )
    bad = deepcopy(meal)
    for y in bad["targets"].values():
        y[1:] = np.nan
    for name, values in h.predict(fit, bad).items():
        np.testing.assert_array_equal(values, changed[name])
        assert min(values) >= 0


def test_joint_jacobian_agrees_with_finite_differences():
    ep, rest, meal = _events()
    system = h._system(ep, [rest, meal], "history_joint")
    n = system.basis.shape[-1]
    x = np.linspace(0.004, 0.009, n + 2)
    scales = np.maximum(0.02, system.basis.std(axis=(0, 1)))
    _, ji, ju = system.responses(x, scales, jac=True)
    step = 1e-6
    for index in range(n + 2):
        delta = np.eye(n + 2)[index] * step
        plus, minus = [system.responses(x + s * delta, scales) for s in (1, -1)]
        for key, j in (("I", ji), ("U", ju)):
            np.testing.assert_allclose(
                (plus[key] - minus[key]) / (2 * step),
                j[..., index],
                rtol=1e-5,
                atol=1e-6,
            )


def test_invalid_inputs_and_forbidden_fit_ids():
    p, rest, meal = _events()
    with pytest.raises(ValueError, match="training"):
        h.fit(p, [rest | {"trajectory_id": "val_other"}], "linear_memory")
    with pytest.raises(ValueError, match="distinct"):
        h.fit(p, [meal, meal], "linear_memory")
    for dt, v in ((float("nan"), 0), (0, 1), (1, -1)):
        with pytest.raises(ValueError, match="nonnegative"):
            h.meal_basis(np.full((1, 10), v), dt, "history_joint")
    with pytest.raises(ValueError, match="budget"):
        h.fit(p, [rest], "linear_memory", budget=-1)
    fit = h.fit(p, [rest], "history_joint", budget=1)
    assert fit["budget"] == fit["nfev"] == 1
    with pytest.raises(ValueError, match="coefficients"):
        h.predict(fit | {"coefficients": [0, 0]}, rest)
    with pytest.raises(ValueError, match="Unknown"):
        h.meal_basis(np.zeros((1, 2)), 1, "parameter_soup")
