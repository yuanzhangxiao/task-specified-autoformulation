"""Verify nested shape changes, matched fitting costs and full-model replay."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_saturating_meal_fit as study
from tests.test_t2_conditional_insulin_fit import routed


def parent():
    row, ep = routed()
    return row, study.previous.fit(ep, [row], "simulated", budget=1)


@pytest.mark.parametrize("signal", study.SOURCES)
def test_zero_curvature_reproduces_every_archived_trajectory(signal):
    row, ep = parent()
    old = study.previous.predict(ep, row, signal)
    for arm in study.ARMS:
        pred = study.predict(ep | {"shape_arm": arm, "curvature": 0.0}, row, signal)
        for k in old:
            np.testing.assert_allclose(old[k], pred[k], rtol=2e-14, atol=1e-10)


@pytest.mark.parametrize("arm", study.ARMS[1:])
def test_change_only_selected_positive_branch_and_restore_autonomous_inputs(arm):
    row, ep = parent()
    model = ep | {
        "shape_arm": arm,
        "curvature": 3,
        "parameters": ep["parameters"]
        | {"i_meal": 1.0, "i_glucose": 1.5, "i_offset": -0.2},
    }
    t = np.asarray(row["time"])
    row = row | {
        "targets": row["targets"]
        | {"Gp": row["targets"]["Gp"] + 180 * np.exp(-(((t - 57) / 6) ** 2))}
    }
    f, gp = study.previous._glucose(
        model, [row], "measured", ep["reference"]["substeps"]
    )
    base = study.previous.diagnostic.conditional_insulin(model, f, gp)
    # Exact independent expectation: a change to the positive term enters both
    # competing secretion expressions, then follows the original insulin ODE.
    ref, p = ep["reference"], model["parameters"]
    zeros = np.zeros_like(f.i0)

    def lag(x, name):
        return study.ode._lag(x, zeros, np.exp(p[name]), f.dt)

    if arm == "saturate_meal":
        x = lag(f.meal, "log_tau_meal")
        delta = p["i_meal"] * (x / (1 + 3 * x) - x)
    else:
        cutoff = np.maximum(f.g0, ref["fasting_glucose"])[:, None]
        x = np.maximum(0, (gp - cutoff) / ref["normalizers"]["Gp"][1])
        delta = p["i_glucose"] * lag(x / (1 + 3 * x) - x, "log_tau_delay")
    expected = base + ref["normalizers"]["I"][1] * lag(delta, "log_tau_insulin")
    y = study.conditional_insulin(model, f, gp)
    np.testing.assert_allclose(y, expected, rtol=2e-14, atol=1e-10)
    assert np.max(base - y) > 0.03 and np.min(y) >= 0
    blind = row | {"targets": {k: [v[0]] for k, v in row["targets"].items()}}
    autonomous = study.predict(model, row, "simulated")
    for k, y in study.predict(model, blind, "simulated").items():
        np.testing.assert_array_equal(y, autonomous[k])
    measured = study.predict(model, row, "measured")
    np.testing.assert_allclose(measured["I"], expected[0, :: f.substeps], atol=1e-10)


def test_matched_fits_score_incumbent_preserve_fixed_coordinates_and_count_every_call():
    row, ep = parent()
    for start in study.STARTS:
        arms = [study.fit(ep, [row], arm, start=start, budget=13) for arm in study.ARMS]
        old = study.recovery.fit(
            ep, [row], "simulated", "control", start=start, budget=13
        )
        assert (
            arms[0]["parameters"] == old["parameters"]
            and arms[0]["objective"] == old["objective"]
        )
        for fit in arms:
            assert 0 < fit["nfev"] <= fit["budget"] == 13
            assert fit["archived_objective"] == pytest.approx(ep["objective"])
            assert fit["objective"] <= min(
                fit["archived_objective"], fit["start_objective"]
            )
            assert fit["start_objective"] == pytest.approx(arms[0]["start_objective"])
            assert fit["start_curvature"] == 0
            assert fit["start_parameters"] == arms[0]["start_parameters"]
            assert ("curvature" in fit["free_parameters"]) == (
                fit["shape_arm"] != "linear"
            )
            assert "i_infusion" not in fit["free_parameters"]
            for key in ep["parameters"].keys() - set(fit["free_parameters"]):
                assert ep["parameters"][key] == fit["parameters"][key]
        assert arms[-1] == study.fit(ep, [row], study.ARMS[-1], start=start, budget=13)


def test_invalid_curvature_cohort_and_measured_holdout_are_rejected():
    row, ep = parent()
    shape = ep | {"shape_arm": "linear", "curvature": 0.0}
    for mod in (
        {"shape_arm": "unknown"},
        {"curvature": 1},
        {"curvature": float("nan")},
        {"shape_arm": "saturate_meal", "curvature": study.B_MAX + 1},
    ):
        with pytest.raises(ValueError, match="registered drive"):
            study.predict(shape | mod, row, "simulated")
    with pytest.raises(ValueError, match="public training"):
        study.predict(shape, row | {"trajectory_id": "validation_1"}, "measured")
    with pytest.raises(ValueError, match="fitting events"):
        study.fit(ep, [row, row], "saturate_meal")
    with pytest.raises(ValueError, match="registered arm/start"):
        study.fit(ep, [row], "saturate_glucose", start="fast", budget=1)
    invalid = deepcopy(row)
    invalid["inputs"][study.ode.MEAL][10] = -1
    with pytest.raises(ValueError, match="nonnegative meal"):
        study.predict(shape, invalid, "simulated")


def test_four_dose_control_recovers_curvature_only_on_the_generating_driver():
    row, ep = parent()
    ids = [f"train_{j:03d}" for j in range(100, 104)]
    ep = ep | {
        "reference": ep["reference"] | {"fit_ids": ids},
        "fit_ids": ids,
        "parameters": ep["parameters"] | {"i_meal": 3.0, "i_glucose": 0.02},
    }
    truth = ep | {"shape_arm": "saturate_meal", "curvature": 1.75}
    rows = []
    for i, amount in zip(ids, [0.25, 0.75, 1.5, 3.0], strict=True):
        r = deepcopy(row)
        r["trajectory_id"] = i
        r["inputs"][study.ode.MEAL] *= amount
        r["targets"] = study.predict(truth, r, "simulated")
        rows.append(r)
    results = {arm: study.fit(ep, rows, arm, budget=900) for arm in study.ARMS}
    assert results["saturate_meal"]["curvature"] == pytest.approx(1.75, abs=0.001)
    assert results["saturate_meal"]["objective"] < 1e-9
    assert min(results[k]["objective"] for k in ("linear", "saturate_glucose")) > 1e-5
