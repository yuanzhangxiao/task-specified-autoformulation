"""Checks for the post hoc Experiment D whole-history bootstrap."""

import json

import numpy as np
import pytest

from scripts import deg_precision as study


def panel() -> np.ndarray:
    """Two short histories per setting, with a shared crossing at age two."""
    data = np.zeros((len(study.SCENARIOS), 2, 5, 4))
    data[:, :, 2:] = 0.25
    return data


def test_first_crossing_of_mean_and_pooled_error():
    data = panel()
    # One individual reaches 20% at 1 then drops. The cohort first reaches 10% at 1.
    data[study.SCENARIOS.index("large"), 0, 1] = 0.2
    data[study.SCENARIOS.index("large"), :, 2] = 0
    means = data.mean(axis=1)
    pred = np.stack([means, means + 0.05])
    scores = study.statistics(means[None], pred)
    assert scores["large_minus_shift50_ge4_years"][0] == -1
    assert scores["poisson_minus_cap4_rmse_pp"][0] == pytest.approx(5.0)


def test_whole_histories_independent_across_settings_paired_across_predictions():
    data = panel()
    data[:, 1, 2:] = 0.75
    pred = np.zeros((2, *data.mean(axis=1).shape))
    result = study.bootstrap(data, pred, draws=1000, seed=42)
    # Whole-history draws reach both possible extremes (0.75 - 0.25) * 3/5.
    change = result["large_minus_shift50_ge4_mean_pp"]
    assert change["interval95"] == pytest.approx([-30.0, 30.0])
    assert result["poisson_minus_cap4_rmse_pp"]["interval95"] == [0.0, 0.0]
    assert result == study.bootstrap(data, pred, draws=1000, seed=42)


def test_censored_draws_counted_and_excluded_from_timing_only():
    data = panel()
    data[study.SCENARIOS.index("large"), :, :, 3] = 0
    shift = data[study.SCENARIOS.index("shift70")]
    shift[:] = 0
    shift[0, 4, 0] = 0.2
    pred = np.zeros((2, *data.mean(axis=1).shape))
    result = study.bootstrap(data, pred, draws=501, seed=41)
    size = result["large_minus_shift50_ge4_years"]
    assert size["estimate"] is None and size["interval95"] is None
    assert size["noncrossing_draws"] == 501
    assert result["large_minus_shift50_ge4_mean_pp"]["estimate"] == -15
    delay = result["shift70_minus_shift50_ge1_years"]
    assert 0 < delay["noncrossing_draws"] < 501
    assert delay["interval95"] == [2, 2]
    assert delay["draws_by_year_difference"] == {"2": 501 - delay["noncrossing_draws"]}


def test_invalid_input_and_checkpoint_drift(tmp_path, monkeypatch):
    (tmp_path / "test.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed frozen input"):
        study.run(tmp_path)
    data = panel()
    pred = np.zeros((2, *data.mean(axis=1).shape))
    with pytest.raises(ValueError, match="histories"):
        study.bootstrap(data[:, :1], pred, draws=10, seed=1)
    with pytest.raises(ValueError, match="predictions matching"):
        study.bootstrap(data, pred[:, :1], draws=10, seed=1)
    monkeypatch.setattr(study, "frozen_panel", lambda _: (data, pred))
    monkeypatch.setattr(study, "DRAWS", 20)
    record = study.run(tmp_path)
    assert study.run(tmp_path) == record
    monkeypatch.setattr(study, "SEED", study.SEED + 1)
    with pytest.raises(ValueError, match="Changed configuration"):
        study.run(tmp_path)
    assert json.loads((tmp_path / "precision.json").read_text()) == record
