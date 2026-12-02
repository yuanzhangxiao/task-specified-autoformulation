"""Matched drive laws, first-meal evidence, and training-only fitting."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_additive_meal_drive as model
from tests.test_t2_paired_peak_delay_fits import fixture


@pytest.mark.parametrize("family", model.FAMILIES)
def test_fixed_coefficients_preserve_original_and_raise_weak_meal(family):
    row, reference = fixture()
    parent = model.base.fit(reference, [row], family, budget=1)
    # Force the low-dose witness: the old stimulated branch stays below basal.
    parent["parameters"]["i_offset"] = -3.0
    old = model.base.predict(parent, row)
    gated = model.predict(parent | {"drive": "gated"}, row)
    additive = model.predict(parent | {"drive": "additive"}, row)
    for k in old:
        np.testing.assert_array_equal(old[k], gated[k])
    np.testing.assert_allclose(gated["I"], 20)
    assert np.max(additive["I"]) > np.max(gated["I"]) + 0.1
    assert np.all(additive["I"] >= gated["I"] - 1e-12)
    np.testing.assert_array_equal(gated["Gp"], additive["Gp"])
    np.testing.assert_array_equal(additive["I"][:15], gated["I"][:15])
    assert additive["I"][0] == row["targets"]["I"][0]
    assert np.all(additive["U"] >= row["auxiliaries"]["Uii"])
    if family == "absorption":
        assert model.equations(family, "additive")["basal_meal_stimulation"].endswith(
            "*A"
        )
    else:
        assert model.equations(family, "additive")["basal_meal_stimulation"].endswith(
            "*M"
        )
        assert (
            "i_meal*M + i_glucose*z"
            in model.equations(family, "additive")["extra_state"]
        )
    assert len(parent["parameters"]) == 18


@pytest.mark.parametrize("family", model.FAMILIES)
def test_meal_free_recovery_and_stimulated_branch_are_unchanged(family):
    row, reference = fixture()
    parent = model.base.fit(reference, [row], family, budget=1)
    parent["parameters"]["i_offset"] = 3.0
    # High unrectified drive dominates before and during this small meal.
    for no_meal in (False, True):
        if no_meal:
            row["inputs"][model.base.ode.MEAL][:] = 0
            row["inputs"][model.base.ode.INFUSION][5:15] = 0.5
            parent["parameters"]["i_offset"] = -3.0
            row["targets"]["I"][0] = 40.0
        old = model.base.predict(parent, row)
        new = model.predict(parent | {"drive": "additive"}, row)
        for k in new:
            np.testing.assert_array_equal(new[k], old[k])
        if no_meal:
            assert 20 < new["I"][-1] < 40


def test_first_rise_excludes_later_pulse_and_uses_preceding_onset():
    row, _ = fixture()
    meal = row["inputs"][model.base.ode.MEAL]
    meal[:] = 0
    assert model.first_meal_interval(row) is None
    meal[3:6] = 1
    meal[17:23] = 1
    assert model.first_meal_interval(row) == (2, 16)
    obs = np.stack([row["targets"][k] for k in model.base.ode.TARGETS], axis=-1)[None]
    obs[0, 8, 1] += 70
    obs[0, 20, 1] += 120
    first = model.FirstRise.from_fit([row], obs)
    np.testing.assert_array_equal(first.truth, [70.0])
    np.testing.assert_array_equal(first.tolerance, [7.0])
    pred = obs.copy()
    pred[0, 20, 1] += 200
    assert first.residuals(pred) == pytest.approx([0.0])
    pred[0, 8, 1] -= 7
    assert first.residuals(pred) == pytest.approx([-model.FIRST_RISE_WEIGHT])
    meal[17:] = 0
    assert model.first_meal_interval(row | {"time": row["time"] * 2}) == (2, 62)


@pytest.mark.parametrize("drive", model.DRIVES)
def test_finite_matched_budget_no_held_targets_and_input_contract(drive):
    row, reference = fixture()
    parent = model.base.fit(reference, [row], "secretion", budget=1)
    ep = model.fit(parent, [row], drive, budget=7)
    assert ep["nfev"] == ep["budget"] == 7
    assert ep["objective"] <= ep["start_objective"]
    assert ep["parameters"].keys() == parent["parameters"].keys()
    row_initials = row | {"targets": {"Gp": [130.0], "I": [20.0]}}
    for k, y in model.predict(ep, row).items():
        np.testing.assert_array_equal(y, model.predict(ep, row_initials)[k])
    with pytest.raises(ValueError, match="training cohort"):
        model.fit(parent, [row | {"trajectory_id": "held"}], drive)
    with pytest.raises(ValueError, match="training cohort"):
        model.fit(ep, [row], drive)
    with pytest.raises(ValueError, match="positive residual budget"):
        model.fit(parent, [row], drive, budget=0)
    negative = deepcopy(row)
    negative["inputs"][model.base.ode.MEAL][0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        model.predict(ep, negative)
    negative = row | {"targets": {"Gp": [130.0], "I": [-1.0]}}
    with pytest.raises(ValueError, match="nonnegative"):
        model.predict(ep, negative)
