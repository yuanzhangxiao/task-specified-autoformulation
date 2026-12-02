"""Mechanism discriminability and cohort integrity of the two timing hypotheses."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_insulin_undershoot_fits as original
from scripts import t2_paired_peak_delay_fits as delay


def fixture():
    """A synthetic meal and a pulse-free parent with positive meal response."""
    t = np.arange(101, dtype=float)
    zero = np.zeros_like(t)
    row = {
        "trajectory_id": "train_toy",
        "time": t,
        "inputs": {
            delay.ode.MEAL: np.maximum(0, 1 - np.abs(t - 20) / 5),
            delay.ode.INFUSION: zero.copy(),
        },
        "auxiliaries": {"Gt": zero + 120, "EGP": zero + 1, "Uii": zero + 1},
        "targets": {"Gp": zero + 130, "I": zero + 20, "U": zero + 3},
    }
    stats = {
        "Gt": [120, 15],
        "Gp": [130, 20],
        "I": [20, 10],
        "EGP": [1, 0.3],
        "Uii": [1, 1],
        "U": [3, 1],
        delay.ode.MEAL: [0, 1],
        delay.ode.INFUSION: [0, 1],
    }
    ref = {
        "family": "glucose_suppression",
        "substeps": 2,
        "fit_ids": ["train_toy"],
        "parameters": {k: v[0] for k, v in delay.parameter_spec("control").items()}
        | {"suppression_gain": 1},
        "scales": {k: stats[k][1] for k in delay.ode.TARGETS},
        "normalizers": stats,
        "basal_level": 20.0,
        "fasting_glucose": 130,
    }
    return row, {"parent": ref, "choice": None, "calibration": None}


def test_control_replays_saved_law_and_both_delay_bypasses_equal_common_control():
    row, ref = fixture()
    ff = delay._forcing(ref["parent"], [row], 2)
    p = ref["parent"]
    control = original._curves(
        p["parameters"], p["normalizers"], ff, p["basal_level"], p["fasting_glucose"]
    )[0]
    endpoints = {k: delay.fit(ref, [row], k, budget=1) for k in delay.FAMILIES}
    y = {k: delay.predict(ep, row) for k, ep in endpoints.items()}
    for i, name in enumerate(delay.ode.TARGETS):
        np.testing.assert_allclose(y["control"][name], control[:, i], atol=1e-12)
    assert [len(e["parameters"]) for e in endpoints.values()] == [17, 17, 18, 18]
    for family in ("absorption", "secretion"):
        bypass = delay.predict(endpoints[family], row, bypass_delay=True)
        for name in delay.ode.TARGETS:
            np.testing.assert_allclose(bypass[name], y["appearance_control"][name])
        assert np.min(y[family]["U"] - row["auxiliaries"]["Uii"]) >= 0
        assert np.min(y[family]["I"]) >= 0
        assert not np.allclose(bypass["I"], y[family]["I"])
    assert not np.allclose(y["absorption"]["Gp"], y["appearance_control"]["Gp"])
    np.testing.assert_array_equal(y["secretion"]["Gp"], y["appearance_control"]["Gp"])


def test_finite_objective_with_flat_observation_and_no_target_leakage():
    row, ref = fixture()
    ep = delay.fit(ref, [row], "secretion", budget=7)
    assert ep["nfev"] == 7
    assert ep["status"] == "evaluation_limit"
    assert np.isfinite(ep["objective"])
    changed = deepcopy(row)
    changed["targets"] = {"Gp": [130], "I": [20]}
    for name, value in delay.predict(ep, row).items():
        np.testing.assert_array_equal(value, delay.predict(ep, changed)[name])
    assert delay.predict(ep, row, substeps=4)["Gp"].shape == row["time"].shape
    row["inputs"][delay.ode.MEAL][:] = 0
    assert np.isfinite(delay.fit(ref, [row], "absorption", budget=2)["objective"])


def test_cohort_and_parameter_contracts():
    row, ref = fixture()
    with pytest.raises(ValueError, match="training cohort"):
        delay.fit(ref, [row | {"trajectory_id": "validation_toy"}], "secretion")
    with pytest.raises(ValueError, match="pulse-free"):
        delay.fit(ref | {"choice": {"gain": 1}}, [row], "absorption")
    with pytest.raises(ValueError, match="budget"):
        delay.fit(ref, [row], "control", budget=0)
    with pytest.raises(ValueError, match="Unknown"):
        delay.equations("unregistered")
    ep = delay.fit(ref, [row], "absorption", budget=1)
    ep["parameters"]["log_tau_delay"] = 1000
    with pytest.raises(ValueError, match="coefficients"):
        delay.predict(ep, row)


def test_fitting_timing_proxy_distinguishes_relative_and_joint_peak_shifts():
    row, _ = fixture()
    t = row["time"]
    truth = np.zeros((1, len(t), 3))
    for j, peak in enumerate((40, 55)):
        truth[0, :, j] = np.exp(-0.5 * ((t - peak) / 3) ** 2)
    features = delay.MealFeatures.from_fit([row], truth, np.ones(3))
    same = features.residuals(truth, 1)[0]
    np.testing.assert_array_equal(same, np.zeros(3))
    shifted = truth.copy()
    shifted[..., 1] = np.roll(shifted[..., 1], 8, axis=1)
    timing, _ = features.residuals(shifted, 1)
    assert timing[0] == 0
    assert timing[1] == pytest.approx(timing[2]) and timing[2] > 0
    shifted[..., 0] = np.roll(shifted[..., 0], 8, axis=1)
    timing, _ = features.residuals(shifted, 1)
    assert timing[0] > 0 and timing[1] > 0
    assert timing[2] == pytest.approx(0, abs=1e-8)
