"""Verify conditional insulin fitting, common objectives and autonomous restoration."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_conditional_insulin_fit as study
from tests.test_t2_meal_peak_revision import parent


def routed():
    row, ep = parent("secretion")
    return row, study.model.fit(ep, [row], "routed", budget=1)


def test_native_grid_replays_both_sources_and_restores_autonomous_forecast():
    row, ep = routed()
    simulated = study.predict(ep, row, "simulated")
    allowed = row | {"targets": {k: [row["targets"][k][0]] for k in ("Gp", "I")}}
    withheld = study.predict(ep, allowed, "simulated")
    for k in simulated:
        np.testing.assert_array_equal(simulated[k], withheld[k])
    # At one substep, supplying forecast Gp knots reproduces every ODE output.
    one = study.predict(ep, row, "simulated", substeps=1)
    proxy = allowed | {"targets": {"Gp": one["Gp"], "I": allowed["targets"]["I"]}}
    conditional = study.predict(ep, proxy, "measured", substeps=1)
    for k in simulated:
        np.testing.assert_allclose(one[k], conditional[k], atol=1e-11, rtol=1e-12)
    modified = deepcopy(row)
    modified["targets"]["Gp"][1:] += 100
    measured = study.predict(ep, modified, "measured")
    assert np.max(abs(measured["I"] - study.predict(ep, row, "measured")["I"])) > 0.1
    assert np.min(measured["I"]) >= 0
    np.testing.assert_array_equal(
        simulated["I"], study.predict(ep, modified, "simulated")["I"]
    )


def test_identical_loss_zero_on_true_insulin_and_sensitive_to_missing_peak():
    row, ep = routed()
    t = np.asarray(row["time"])
    y = 22 + 65 * np.exp(-(((t - 38) / 8) ** 2)) + 40 * np.exp(-(((t - 77) / 9) ** 2))
    g = 100 + 30 * np.exp(-(((t - 59) / 10) ** 2))
    row = row | {"targets": {"I": y, "Gp": g}}
    ev = study.InsulinEvidence.from_fit([row], ep["reference"])
    np.testing.assert_allclose(ev.residuals(y[None]), 0, atol=1e-12)
    assert len(ev.contrasts["peak_height"].truth) > 2
    assert np.any(ev.residuals((y - 40 * np.exp(-(((t - 77) / 9) ** 2)))[None]))


@pytest.mark.parametrize("source", study.SOURCES)
def test_deterministic_multiple_starts_keep_archived_candidate_and_frozen_coordinates(
    source,
):
    row, ep = routed()
    incumbent = study.fit(ep, [row], source, budget=1)
    assert incumbent["objective"] == incumbent["start_objective"]
    assert incumbent["nfev"] == incumbent["budget"] == 1
    assert incumbent["parameters"] == ep["parameters"]
    fits = [study.fit(ep, [row], source, budget=12, start=s) for s in study.STARTS]
    assert len({v["start_parameters"]["log_tau_delay"] for v in fits}) >= 2
    for f in fits:
        assert f["objective"] <= f["archived_objective"] == incumbent["objective"]
        assert f["objective"] <= f["start_objective"]
        assert f["nfev"] <= f["budget"] == 12
        assert (
            len(f["free_parameters"]) == 6 and "i_infusion" not in f["free_parameters"]
        )
        for k in set(ep["parameters"]) - set(f["free_parameters"]):
            assert f["parameters"][k] == ep["parameters"][k]
    np.testing.assert_array_equal(
        study.predict(fits[0], row, "simulated")["Gp"],
        study.predict(ep, row, "simulated")["Gp"],
    )
    assert fits[-1] == study.fit(ep, [row], source, budget=12, start=study.STARTS[-1])


def test_reject_changed_cohorts_invalid_bounds_and_official_targets():
    row, ep = routed()
    with pytest.raises(ValueError, match="fitting events"):
        study.fit(ep, [row, row], "measured")
    with pytest.raises(ValueError, match="fitting events"):
        study.fit(ep, [row | {"trajectory_id": "validation_1"}], "measured")
    with pytest.raises(ValueError, match="registered start"):
        study.fit(ep, [row], "measured", start="fast", budget=1)
    with pytest.raises(ValueError, match="source"):
        study.predict(ep, row, "new")
    with pytest.raises(ValueError, match="public training"):
        study.predict(ep, row | {"trajectory_id": "test_1"}, "measured")
    with pytest.raises(ValueError, match="Invalid primary coefficients"):
        study.fit(
            ep | {"parameters": ep["parameters"] | {"i_meal": -1}}, [row], "simulated"
        )


def test_conditional_refit_recovers_two_peaks_in_a_known_feasible_equation():
    row, endpoint = routed()
    t = row["time"]

    # A known solution lets us distinguish a numerical regression from a genuine
    # failure to find a second peak in the benchmark's observations.
    def triangular(center, width):
        return np.maximum(0, 1 - abs(t - center) / width)

    row["inputs"][study.model.base.ode.MEAL] += triangular(55, 5)
    row["targets"]["Gp"] += 70 * triangular(32, 12) + 95 * triangular(70, 12)
    truth = endpoint | {
        "parameters": endpoint["parameters"]
        | {
            "i_meal": 1.0,
            "i_glucose": 1.4,
            "i_offset": -1.0,
            "i_egp": 0.0,
            "log_tau_insulin": np.log(4.0),
            "log_tau_delay": np.log(4.0),
        }
    }
    row["targets"]["I"] = study.predict(truth, row, "measured")["I"]
    fitted = study.fit(endpoint, [row], "measured", budget=400)

    def peaks(ep):
        y = study.predict(ep, row, "measured")["I"]
        return study.diagnostic.shapes.peaks(t, y, 0)

    assert peaks(endpoint) == []
    assert peaks(truth) == peaks(fitted) == [38, 76]
    assert fitted["objective"] < 1e-8 * fitted["start_objective"]
