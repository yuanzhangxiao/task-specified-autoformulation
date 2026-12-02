"""Verify recovery grid replay against its saved nominal values."""

import pytest

from scripts import check_t2_peak_recovery_grid as grid
from tests.test_t2_conditional_insulin_fit import routed


@pytest.mark.parametrize("signal", grid.study.engine.SOURCES)
def test_grid_compares_fixed_vectors_and_detects_modified_reference(signal):
    row, ep = routed()
    var = dict.fromkeys(("Gp", "I", "U"), 1.0)
    prediction = grid.study.engine.predict(ep, row, signal)
    score = grid.study.old.prior.scores.measure(row, prediction, var)
    observed, saved = grid.study.recovery_details(score, row, prediction["I"], signal)
    metrics, result = grid.compare(row, ep, signal, var, saved, observed)
    assert metrics[0] == score and result["original"] == saved
    assert result["max_curve_difference"]["I"] > 0
    assert result["refined"]["rmse"] == metrics[1]["insulin_rmse"]
    with pytest.raises(ValueError, match="original-grid replay"):
        grid.compare(row, ep, signal, var, saved | {"rmse": -1}, observed)


def test_split_replay_requires_the_saved_fit_ids_and_exactly_one_role():
    row, ep = routed()
    split = {"fit_ids": ep["fit_ids"], "selection_ids": [], "assessment_ids": []}
    var = dict.fromkeys(("Gp", "I", "U"), 1.0)
    with pytest.raises(ValueError, match="two observed"):
        grid.split_meal_replay(ep, row, split, var)
    with pytest.raises(ValueError, match="registered fold"):
        grid.split_meal_replay(ep, row, split | {"selection_ids": ep["fit_ids"]}, var)
