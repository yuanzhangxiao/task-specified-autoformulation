"""Check meal constraints, matched starts and forecast isolation in recovery fitting."""

import numpy as np
import pytest

from scripts import t2_peak_recovery_fit as study
from tests.test_t2_conditional_insulin_fit import routed


def test_target_observed_zero_and_detects_lost_peak_or_shifted_terminal_level():
    t = np.arange(181, dtype=float)

    def bump(center):
        return 50 * np.maximum(1 - abs(t - center) / 15, 0)

    y = 30 + bump(37) + 0.7 * bump(82)
    meal = study.MealEvidence.from_row(0, t, y, 10)
    res, rank = study._target([meal], y[None])
    np.testing.assert_allclose(res, 0, atol=1e-12)
    assert rank == (0, 0)
    missing = y - 0.7 * bump(82)
    res, rank = study._target([meal], missing[None])
    assert rank == (1, 1) and max(res) > 0
    drift = y + 10 * np.maximum(0, t - 160) / 20
    res, rank = study._target([meal], drift[None])
    assert rank == (1, 2) and max(res) > 0
    shift = 30 + bump(37) + 0.7 * bump(100)
    assert not meal.ordered_peaks(shift)


@pytest.mark.parametrize("signal", study.SOURCES)
def test_paired_trust_region_fits_share_sources_bounds_and_keep_archive(signal):
    row, init = routed()
    prev = study.previous.fit(init, [row], signal, budget=12)
    for start in ("archived", "fast"):
        fits = [
            study.fit(prev, [row], signal, mode, start=start, budget=16)
            for mode in study.MODES
        ]
        assert fits[0]["start_parameters"] == fits[1]["start_parameters"]
        for fit in fits:
            assert fit["nfev"] <= 16
            assert len(fit["free_parameters"]) == 6
            assert study.selection_key(fit) <= tuple(fit["archived_rank"])
            assert study.selection_key(fit) <= tuple(fit["start_rank"])
            for k in prev["parameters"].keys() - set(fit["free_parameters"]):
                assert fit["parameters"][k] == prev["parameters"][k]
            assert np.min(study.predict(fit, row, signal)["I"]) >= 0
        assert fits[0]["archived_objective"] == pytest.approx(
            prev["objective"], abs=1e-12
        )
        assert fits[0]["rank"] == [fits[0]["objective"]]
        # Replaying a control through the historical objective at equal budget
        # must reach the identical parameter vector.
        endpoint = {k: v for k, v in prev.items() if k != "fit_source"}
        replay = study.previous.fit(endpoint, [row], signal, start=start, budget=16)
        assert replay["parameters"] == fits[0]["parameters"]


def test_forecast_cannot_use_measured_glucose_and_refit_requires_exact_archive():
    row, init = routed()
    prev = study.previous.fit(init, [row], "simulated", budget=1)
    fit = study.fit(prev, [row], "simulated", "targeted", budget=1)
    assert fit["parameters"] == prev["parameters"] and fit["nfev"] == 1
    blind = row | {"targets": {k: [v[0]] for k, v in row["targets"].items()}}
    np.testing.assert_array_equal(
        study.predict(fit, blind, "simulated")["I"],
        study.predict(fit, row, "simulated")["I"],
    )
    for invalid in (init, fit):
        with pytest.raises(ValueError, match="matching archived"):
            study.fit(invalid, [row], "simulated", "targeted", budget=1)
    with pytest.raises(ValueError, match="matching archived"):
        study.fit(prev, [row], "measured", "targeted", budget=1)
    with pytest.raises(ValueError, match="fitting events"):
        study.fit(prev, [row, row], "simulated", "control", budget=1)
