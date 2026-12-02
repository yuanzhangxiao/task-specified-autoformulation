"""Check lag sign, absolute timing, and the fixed observed-event denominator."""

import numpy as np
import pytest

from scripts import t2_paired_peak_scores as metrics


def toy():
    t = np.arange(101.0)
    obs = {
        "Gp": 10 + 20 * np.exp(-(((t - 30) / 5) ** 2)),
        "I": 10 + 25 * np.exp(-(((t - 45) / 5) ** 2)),
        "U": np.full_like(t, 2),
    }
    b = metrics.checklist.prior.base
    return {
        "time": t.tolist(),
        "targets": obs,
        "inputs": {b.MEAL: (t == 10).astype(float), b.INFUSION: t * 0},
    }


def test_signed_lag_and_absolute_timing_use_real_clock():
    row = toy()
    obs = row["targets"]
    t = np.asarray(row["time"])
    row["time"] = (t * 2).tolist()
    var = dict.fromkeys(obs, 5.0)
    score = metrics.measure(row, obs | {"I": np.roll(obs["I"], -3)}, var)
    pair = score["paired_peaks"]
    assert pair["observed"]["lag_min"] == pytest.approx(30)
    assert pair["lag_error_min"] == pytest.approx(-6)
    assert pair["all_within_10"]
    shifted = metrics.measure(row, {k: np.roll(v, 8) for k, v in obs.items()}, var)
    pair = shifted["paired_peaks"]
    assert pair["lag_error_min"] == 0
    assert not pair["all_within_10"]


def test_boundary_and_tied_forecasts_remain_in_observed_denominator():
    row = toy()
    obs = row["targets"]
    var = dict.fromkeys(obs, 5.0)
    good = metrics.measure(row, obs, var)
    bad = metrics.measure(row, obs | {"I": np.arange(101.0)}, var)
    tie = metrics.measure(row, obs | {"Gp": np.ones(101)}, var)
    assert bad["paired_peaks"]["forecast"]["I"]["status"] == "boundary"
    assert tie["paired_peaks"]["forecast"]["Gp"]["status"] == "tied"
    bad_obs = row | {"targets": obs | {"Gp": np.ones(101)}}
    unscorable = metrics.measure(bad_obs, obs, var)
    events = {"good": good, "edge": bad, "tie": tie, "obs": unscorable}
    summary = metrics.summarize(dict.fromkeys(events, row), events)["meal_only"]
    p = summary["paired_peaks"]
    assert p["applicable"] == 3
    assert p["predicted_pairs"] == p["all_within_10"] == p["all_checks_and_timing"] == 1
    assert p["lag_mae_min"] == 0.0 and p["lag_mae_n"] == 1
    assert p["forecast_pair_unavailable"] == ["edge", "tie"]
    assert p["observed_pair_unavailable"] == ["obs"]


def test_no_meal_has_no_measurable_pair():
    row = toy()
    row["inputs"][metrics.checklist.prior.base.MEAL][:] = 0
    result = metrics.measure(row, row["targets"], dict.fromkeys(row["targets"], 1))
    assert result["paired_peaks"]["observed"] is None
    score = metrics.summarize({"event": row}, {"event": result})["no_meal"]
    assert score["paired_peaks"]["applicable"] == 0
    assert score["paired_peaks"]["lag_mae_min"] is None
