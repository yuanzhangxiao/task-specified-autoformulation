"""Separate insulin drive misspecification from upstream glucose forecast errors."""

import numpy as np
import pytest

from scripts import check_t2_peak_revision_glucose_input as audit
from tests.test_t2_meal_peak_revision import parent


@pytest.mark.parametrize("family", audit.trial.engine.FAMILIES)
@pytest.mark.parametrize("mode", audit.MODES)
def test_native_solver_roundtrip_and_observed_glucose_changes_insulin(family, mode):
    row, ep = parent(family)
    ep = ep | {"mode": mode}
    ep["parameters"].update(
        i_glucose=2, i_egp=0, i_offset=-4, log_tau_insulin=np.log(8)
    )
    with pytest.raises(ValueError, match="separate"):
        audit.replay(ep, row)
    row = row | {"trajectory_id": "train_another"}
    row["targets"]["Gp"] = row["targets"]["Gp"] + 100 * np.exp(
        -(((row["time"] - 45) / 15) ** 2)
    )
    record = audit.replay(ep, row)
    assert record["native_grid_max_round_trip_error"] < 1e-10
    f = record["features"]
    assert f["observed"]["first_rise"] == 0
    assert (
        f["observed_glucose"]["first_rise"] > f["simulated_glucose"]["first_rise"] + 5
    )
    assert f["observed_glucose"]["gp_peak_min"] == f["observed"]["gp_peak_min"] == 45
    assert f["observed_glucose"]["peak_times_min"]


def test_invalid_conditioning_signal_and_empty_meal_are_rejected():
    row, ep = parent("secretion")
    ep = ep | {"mode": "control"}
    forcing = audit.trial.engine.base._forcing(ep["reference"], [row], 2)
    with pytest.raises(ValueError, match="native-grid"):
        audit.conditional_insulin(ep, forcing, np.ones_like(forcing.meal))
    v = row["time"]
    with pytest.raises(ValueError, match="meal schedule"):
        audit.features(v, 0 * v, 1 + v, 1 + v)
