"""Check profile-start loss accounting and the fitting-only boundary."""

import pytest

from scripts import check_t2_saturation_profile_start as diagnostic
from tests.test_t2_saturating_meal_fit import parent


def test_profile_start_uses_only_fitting_mse_and_full_loss_includes_parent():
    row, ep = parent()
    p = ep["parameters"]["i_meal"]
    nominal = {
        "decision": "saturate_meal",
        "terms": {
            "saturate_meal": {"curvature_grid": [0, 0.25], "gain_grid": [p, p + 0.1]}
        },
    }
    starts = diagnostic.profile_starts(ep, [row], nominal)
    assert starts["saturate_meal"]["profile_mse"] <= starts["linear"]["profile_mse"]
    for arm, start in starts.items():
        rec = diagnostic.continue_fit(ep, [row], arm, start, 2)
        assert rec["nfev"] == 2
        assert rec["solver_terminal"] is None
        assert rec["objective"] <= rec["original_objective"]
        assert (
            rec["free"][-1] == "curvature"
            if arm != "linear"
            else "curvature" not in rec["free"]
        )
        assert sum(rec["loss_components"]["start"].values()) == pytest.approx(
            rec["start_objective"]
        )
    with pytest.raises(ValueError, match="fitting rows"):
        diagnostic.profile_starts(ep, [row | {"trajectory_id": "official"}], nominal)
    with pytest.raises(ValueError, match="original fitting cohort"):
        diagnostic.continue_fit(ep, [row, row], "linear", starts["linear"], 12)
