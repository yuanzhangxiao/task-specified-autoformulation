"""Check the causal routing, training contrasts, and matched continuation arms."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_meal_peak_revision as trial
from tests.test_t2_paired_peak_delay_fits import fixture


def parent(family):
    row, reference = fixture()
    fit = trial.base.fit(reference, [row], family, budget=1)
    return row, trial.prior.fit(fit, [row], "combined", budget=1)


@pytest.mark.parametrize("family", trial.FAMILIES)
def test_equal_control_warm_start_and_positive_forecasts_without_target_access(family):
    row, ep = parent(family)
    y = trial.prior.predict(ep, row)
    only_initials = row | {"targets": {k: [row["targets"][k][0]] for k in ("Gp", "I")}}
    outputs = {}
    for mode in trial.MODES:
        fitted = trial.fit(ep, [row], mode, budget=1)
        assert len(fitted["parameters"]) == 18
        assert fitted["parameters"] == ep["parameters"]
        assert fitted["nfev"] == 1
        assert fitted["fixed_parameters"] == {
            "i_infusion": ep["parameters"]["i_infusion"]
        }
        if mode == "control":
            assert fitted["objective"] == pytest.approx(ep["objective"], abs=1e-12)
        pred = trial.predict(fitted, only_initials)
        assert np.min(pred["I"]) >= 0 and np.all(pred["U"] >= row["auxiliaries"]["Uii"])
        for k, val in pred.items():
            np.testing.assert_array_equal(val, trial.predict(fitted, row)[k])
            if mode != "routed":
                np.testing.assert_allclose(val, y[k], rtol=1e-13, atol=1e-13)
        outputs[mode] = pred
    if family == "absorption":
        assert np.max(outputs["routed"]["Gp"] - y["Gp"]) > 0.1
    else:
        np.testing.assert_allclose(outputs["routed"]["Gp"], y["Gp"])
    assert not np.allclose(outputs["routed"]["I"], y["I"])


def test_both_channels_and_valleys_guided_by_fixed_observed_comparisons():
    row, _ = fixture()
    t = row["time"]
    pulse = np.maximum(0, 1 - abs(t - 38) / 15) + 1.3 * np.maximum(
        0, 1 - abs(t - 77) / 13
    )
    obs = np.zeros((2, len(t), 3))
    obs[0, :, :2] = np.c_[150 + 40 * pulse, 25 + 80 * pulse]
    obs[1, :, :2] = [150, 25]
    fasting = deepcopy(row)
    fasting["inputs"][trial.base.ode.MEAL][:] = 0
    checks = trial.TimingEvidence.from_fit([row, fasting], obs, np.array([30, 50, 2]))
    local, rest = checks.residuals(obs)
    assert not np.any(local) and not np.any(rest)
    e, a, b, ch = checks.indices
    assert np.all(e == 0)
    for k in (0, 1):
        pairs = set(zip(a[ch == k], b[ch == k], strict=True))
        assert {(38, 28), (38, 48), (77, 67), (77, 87)} <= pairs
        assert any(peak == 77 and 48 < valley < 67 for peak, valley in pairs)
        bad = obs.copy()
        bad[0, :, k] = np.mean(obs[0, :, k])
        local, rest = checks.residuals(bad)
        assert (
            np.any(local[ch == k]) and not np.any(local[ch != k]) and not np.any(rest)
        )
    bad = obs.copy()
    bad[1, -1, :2] += 10
    local, rest = checks.residuals(bad)
    assert not local.any() and np.count_nonzero(rest) == 2
    fasting["inputs"][trial.base.ode.INFUSION][0] = 1
    assert not trial.TimingEvidence.from_fit(
        [row, fasting], obs, np.array([30, 50, 2])
    ).fasting.size


def test_fasting_gate_and_routed_state_definitions():
    row, ep = parent("secretion")
    ep["parameters"].update(i_glucose=2.0, g_offset=2.0, i_offset=-6.0)
    row["targets"]["Gp"][0] -= 25
    orig = trial.predict(ep | {"mode": "timing"}, row)
    anchored = trial.predict(ep | {"mode": "fasting"}, row)
    assert np.max(orig["I"] - anchored["I"]) > 2
    assert np.min(orig["I"] - anchored["I"]) >= -1e-10
    for fam in trial.FAMILIES:
        eq = trial.equations(fam, "routed")
        assert "g_meal*M" in eq["glucose"]
        if fam == "secretion":
            assert (
                "S(0)=0" in eq["extra_state"] and eq["glucose_stimulation"] == "K=sdI*S"
            )
        else:
            assert "i_meal*A" in eq["stimulated"]
    with pytest.raises(ValueError, match="Unknown"):
        trial.equations("secretion", "guess")


def test_continuations_refuse_changed_or_duplicated_cohorts_and_invalid_modes():
    row, ep = parent("absorption")
    with pytest.raises(ValueError, match="cohort"):
        trial.fit(ep, [row, row], "control")
    with pytest.raises(ValueError, match="cohort"):
        trial.fit(ep, [row | {"trajectory_id": "validation_001"}], "timing")
    with pytest.raises(ValueError, match="cohort"):
        trial.fit(ep | {"mode": "timing"}, [row], "timing")
    with pytest.raises(ValueError, match="evaluation budget"):
        trial.fit(ep, [row], "routed", budget=0)
    with pytest.raises(ValueError, match="endpoint"):
        trial.fit(ep | {"drive": "gated"}, [row], "routed")
