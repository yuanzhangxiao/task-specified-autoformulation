"""Separate a physical equation change from coefficient and solver changes."""

import numpy as np
import pytest

from scripts import check_t2_additive_meal_drive as audit
from tests.test_t2_paired_peak_delay_fits import fixture


@pytest.mark.parametrize("family", ["absorption", "secretion"])
def test_fixed_coefficients_lift_low_meal_without_changing_fasting(family):
    row, reference = fixture()
    ep = audit.previous.primary.fits.fit(reference, [row], family, budget=1)
    # Make stimulated production stay below basal throughout this example.
    ep["parameters"].update(i_offset=-5.0, i_egp=0.0, i_glucose=0.0, i_meal=0.8)
    var = {k: v**2 for k, v in ep["reference"]["scales"].items()}
    with pytest.raises(ValueError, match="separate training"):
        audit.equation_effect(ep, row, var)
    held = row | {"trajectory_id": "train_held"}
    effect = audit.equation_effect(ep, held, var)
    assert effect["max_insulin_increase"] > 0
    assert effect["first_meal"]["gated"]["predicted_rise"] == pytest.approx(0)
    assert effect["first_meal"]["additive"]["predicted_rise"] > 0
    fasting = held | {
        "inputs": held["inputs"] | {audit.scores.MEAL: np.zeros_like(row["time"])}
    }
    assert audit.equation_effect(ep, fasting, var)["max_insulin_increase"] == 0


def test_grid_audit_rejects_forecast_from_wrong_equation():
    row, reference = fixture()
    ep = audit.previous.primary.fits.fit(reference, [row], "absorption", budget=1)
    ep["drive"] = "additive"
    var = {k: v**2 for k, v in ep["reference"]["scales"].items()}
    held = row | {"trajectory_id": "train_held"}
    saved = audit.fits.predict(ep, held)
    assert audit.grid_check(ep, held, saved, var)["substeps_per_observation"] == [2, 8]
    with pytest.raises(AssertionError):
        audit.grid_check(ep, held, saved | {"I": saved["I"] + 1}, var)
