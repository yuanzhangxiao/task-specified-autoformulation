"""Mechanism and provenance checks on the frozen-coefficient delay replay."""

import pytest

from scripts import check_t2_paired_peak_delays as check
from tests.test_t2_paired_peak_delay_fits import fixture


def test_omitted_replay_attributes_secretion_delay_and_checks_saved_forecast():
    row, ref = fixture()
    ep = check.trial.fits.fit(ref, [row], "secretion", budget=1)
    variances = {k: v**2 for k, v in ref["parent"]["scales"].items()}
    forecast = check.trial.fits.predict(ep, row)
    with pytest.raises(ValueError, match="omitted"):
        check.replay(ep, row, forecast, variances)
    omitted = row | {"trajectory_id": "train_separate", "targets": forecast}
    events, effects = check.replay(ep, omitted, forecast, variances)
    assert set(events) == {"fitted", "finer_grid", "instantaneous"}
    assert events["fitted"]["nmse"] == 0
    assert effects["max_delay_effect"]["Gp"] == 0
    assert effects["max_delay_effect"]["I"] > 0
    assert effects["max_meal_effect_on_Gp_with_auxiliaries_fixed"] > 0
    assert effects["max_delayed_insulin_action_effect_on_U"] > 0
    wrong = forecast | {"I": forecast["I"] + 1}
    with pytest.raises(AssertionError):
        check.replay(ep, omitted, wrong, variances)
