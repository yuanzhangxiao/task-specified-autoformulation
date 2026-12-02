"""Check restart ordering, conditional scoring, and matched historical controls."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import check_t2_original_fit_restarts as original
from scripts import run_t2_conditional_insulin_fit as trial
from tests.test_t2_meal_peak_revision import parent


def test_restart_winner_uses_fit_loss_with_prespecified_tie_break():
    starts = {
        k: {"objective": loss}
        for k, loss in zip(trial.engine.STARTS, (1, 0.5, 0.5), strict=True)
    }
    assert trial.choose(starts) == "fast"
    starts["archived"]["objective"] = 0.5
    assert trial.choose(starts) == "archived"


def test_conditional_output_keeps_insulin_score_separate_from_full_forecast():
    row, ep = parent("secretion")
    ep["mode"] = "routed"
    event, curves, forecasts = trial.evaluate(
        {"archived": ep}, row, dict.fromkeys(ep["reference"]["scales"], 1.0)
    )
    assert event["scores"]["archived"]["measured"]["full_nmse"] is None
    assert (
        event["scores"]["archived"]["simulated"]["full_nmse"]
        == forecasts["archived"]["nmse"]
    )
    assert event["observed"]["meal_count"] == forecasts["archived"]["meal_count"]
    assert len(curves["archived"]["measured"]) == len(row["time"])


def test_original_restart_reuses_all_other_coefficients_and_replays_source_loss():
    row, primary = parent("secretion")
    archived = trial.prior.engine.fit(primary, [row], "routed", budget=5)
    saved = deepcopy(archived["parameters"])
    for key, factor in original.FACTORS.items():
        start = original.starting_point(archived, factor)
        affected = {k for k, v in saved.items() if start["parameters"][k] != v}
        assert affected <= {"log_tau_insulin", "log_tau_delay"}
        assert "mode" not in start
        assert archived["parameters"] == saved
        if key == "continue":
            replay = trial.prior.engine.fit(start, [row], "routed", budget=1)
            np.testing.assert_allclose(replay["objective"], archived["objective"])
    with pytest.raises(ValueError, match="registered"):
        original.starting_point(archived, -1)


def test_refuse_unmatched_source_and_invalid_budget(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        trial.run(tmp_path, budget=1)
    with pytest.raises(FileNotFoundError):
        trial.source_plan(tmp_path, {})
