"""Verify the fixed-coefficient threshold counterfactual on a controlled ODE."""

import numpy as np
import pytest

from scripts import check_t2_fasting_glucose_anchor as audit
from tests.test_t2_paired_peak_delay_fits import fixture


@pytest.mark.parametrize(
    "family,drive", [("absorption", "glucose"), ("secretion", "combined")]
)
def test_threshold_preserves_high_starts_and_cuts_start_below_fasting(family, drive):
    row, reference = fixture()
    ep = audit.fits.base.fit(reference, [row], family, budget=1)
    ep["drive"] = drive
    ep["parameters"].update(g_offset=2.0, i_offset=-7.0, i_egp=0.0, i_glucose=4.0)
    with pytest.raises(ValueError, match="separate event"):
        audit.replay(ep, row)
    row = row | {"trajectory_id": "train_distinct"}
    # A recorded starting glucose at or above Gfast gives identical thresholds.
    unchanged = audit.replay(ep, row)
    for name, y in unchanged["initial"].items():
        np.testing.assert_array_equal(y, unchanged["initial_or_fasting"][name])
    row["targets"]["Gp"][0] -= 20.0
    changed = audit.replay(ep, row)
    lower, raised = (changed[k] for k in audit.ANCHORS)
    np.testing.assert_array_equal(lower["Gp"], raised["Gp"])
    assert np.max(lower["I"] - raised["I"]) > 2
    assert np.min(lower["I"] - raised["I"]) >= -1e-9
    assert np.all(raised["U"] >= row["auxiliaries"]["Uii"])
    assert np.min(lower["U"] - raised["U"]) >= -1e-9


def test_rejects_a_model_without_glucose_recruitment():
    row, reference = fixture()
    ep = audit.fits.base.fit(reference, [row], "absorption", budget=1)
    with pytest.raises(ValueError, match="comparison model"):
        audit.replay(ep | {"drive": "gated"}, row | {"trajectory_id": "train_new"})
