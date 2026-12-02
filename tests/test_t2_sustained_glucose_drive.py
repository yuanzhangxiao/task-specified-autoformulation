"""Check the causal production terms, matched fitting, and within-meal evidence."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_sustained_glucose_drive as model
from tests.test_t2_paired_peak_delay_fits import fixture


@pytest.mark.parametrize("family", model.FAMILIES)
def test_control_replays_and_all_modes_share_one_upstream_glucose_curve(family):
    row, reference = fixture()
    parent = model.base.fit(reference, [row], family, budget=1)
    outputs = {d: model.predict(parent | {"drive": d}, row) for d in model.DRIVES}
    for d in model.prior.DRIVES:
        original = model.prior.predict(parent | {"drive": d}, row)
        for k in original:
            np.testing.assert_array_equal(outputs[d][k], original[k])
    for output in outputs.values():
        np.testing.assert_array_equal(output["Gp"], outputs["gated"]["Gp"])
        assert output["I"].min() >= 0 and np.all(
            output["U"] >= row["auxiliaries"]["Uii"]
        )
    # Removing a nonnegative term from a shared basal branch can only lower insulin.
    for d in ("glucose", "additive"):
        assert np.all(outputs["combined"]["I"] >= outputs[d]["I"] - 1e-12)


def test_superposed_meal_remains_active_when_high_stimulus_masks_the_graded_branch():
    row, reference = fixture()
    ep = model.base.fit(reference, [row], "secretion", budget=1)
    ep["parameters"].update(i_offset=3, i_egp=0, i_glucose=0.5)
    gated = model.predict(ep | {"drive": "gated"}, row)
    clipped = model.predict(ep | {"drive": "combined"}, row)
    dual = model.predict(ep | {"drive": "superposed"}, row)
    np.testing.assert_array_equal(gated["I"], clipped["I"])
    assert np.max(dual["I"] - gated["I"]) > 0.1
    np.testing.assert_allclose(dual["I"][:15], gated["I"][:15], atol=1e-12)
    row["inputs"][model.base.ode.MEAL] *= 0
    for k, v in model.predict(ep | {"drive": "gated"}, row).items():
        np.testing.assert_array_equal(
            v, model.predict(ep | {"drive": "superposed"}, row)[k]
        )


def test_glucose_recruitment_uses_simulated_change_from_initial_condition():
    row, reference = fixture()
    ep = model.base.fit(reference, [row], "absorption", budget=1)
    ep["parameters"].update(i_offset=-5, i_egp=0, g_offset=3.0)
    row["inputs"][model.base.ode.MEAL] *= 0
    gated = model.predict(ep | {"drive": "gated"}, row)
    induced = model.predict(ep | {"drive": "glucose"}, row)
    assert np.max(induced["I"] - gated["I"]) > 1
    assert induced["I"][0] == gated["I"][0]
    permitted = row | {"targets": {k: [row["targets"][k][0]] for k in ("I", "Gp")}}
    for k, y in model.predict(ep | {"drive": "combined"}, permitted).items():
        np.testing.assert_array_equal(y, induced[k])
    # Change Gp(0) so the simulated glucose can only fall below its initial value.
    higher = deepcopy(row)
    higher["targets"]["Gp"][0] = 200.0
    np.testing.assert_allclose(
        model.predict(ep | {"drive": "glucose"}, higher)["I"],
        model.predict(ep | {"drive": "gated"}, higher)["I"],
    )


def test_first_phase_interpolation_preserves_shape_when_peak_heights_tie():
    row, _ = fixture()
    t = row["time"]
    m = row["inputs"][model.base.ode.MEAL]
    m[:] = 0
    m[3:5] = 1
    m[18:21] = 1
    # Initial window is minutes 2 to 17. Every phase except its endpoint is off-grid.
    observation = np.stack(
        [row["targets"][k] for k in model.base.ode.TARGETS], axis=-1
    )[None]
    observation[0, :, 1] = 20 + 2 * t
    first = model.PhaseRises.from_fit([row], observation)
    np.testing.assert_allclose(first.observed, [[7.5, 15, 22.5, 30]])
    np.testing.assert_allclose(first.residuals(observation), 0)
    pred = observation.copy()
    pred[0, 5:7, 1] += 4
    pred[0, 18:, 1] += 100
    expected = model.PHASE_WEIGHT * 4 / (first.tolerance[0] * 2)
    np.testing.assert_allclose(first.residuals(pred), [expected, 0, 0, 0])
    m *= 0
    assert model.PhaseRises.from_fit([row], observation) is None


@pytest.mark.parametrize("drive", model.DRIVES)
def test_training_only_budget_and_freezing_the_unexcited_infusion_gain(drive):
    row, reference = fixture()
    ep = model.base.fit(reference, [row], "absorption", budget=1)
    ep["parameters"]["i_infusion"] = 0.0
    m = model.fit(ep, [row], drive, budget=25)
    assert 0 < m["nfev"] <= 25 and m["objective"] <= m["start_objective"]
    assert len(m["parameters"]) == 18 and not m["infusion_excited"]
    assert (
        m["fixed_parameters"] == {"i_infusion": 0.0}
        and m["parameters"]["i_infusion"] == 0.0
    )
    row["inputs"][model.base.ode.INFUSION][15:18] = 0.1
    excited = model.fit(ep, [row], drive, budget=1)
    assert excited["infusion_excited"] and excited["fixed_parameters"] == {}
    with pytest.raises(ValueError, match="training cohort"):
        model.fit(ep, [row | {"trajectory_id": "validation_017"}], drive)
    with pytest.raises(ValueError, match="budget"):
        model.fit(ep, [row], drive, budget=0)


def test_undefined_equations_rejected():
    with pytest.raises(ValueError, match="production law"):
        model.equations("absorption", "undefined")
