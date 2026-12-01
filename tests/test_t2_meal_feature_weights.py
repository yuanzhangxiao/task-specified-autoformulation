"""Check shape fitting on a small synthetic meal and the selection boundaries."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import fit_t2_meal_feature_weights as weights
from scripts import run_t2_meal_feature_weights as trial
from tests.test_t2_meal_response_capacity import small_events


def test_fit_keeps_model_size_and_matches_causal_replay():
    rows, parent = small_events()
    base = weights.local.fit(parent, rows, 12)
    revised = weights.fit(base, rows, "both")
    for key in ("reference", "centers", "scale", "width", "size", "fit_ids"):
        assert revised[key] == base[key]
    assert len(revised["alpha"]) == len(base["alpha"])
    assert len(revised["beta"]) == len(base["beta"])
    assert not np.allclose(revised["alpha"], base["alpha"])
    for k, v in trial.forecast(revised, rows[0]).items():
        np.testing.assert_allclose(v, trial.forecast(base, rows[0])[k])
    future = deepcopy(rows[1])
    future["targets"]["I"][1:] = 9e4
    future["auxiliaries"]["Gt"][140:] += 200
    for k, v in trial.forecast(revised, future).items():
        np.testing.assert_allclose(v[:140], trial.forecast(revised, rows[1])[k][:140])
    with pytest.raises(ValueError, match="source fitting cohort"):
        weights.fit(base, rows[:1], "both")


def test_late_change_uses_interpolation_for_unsampled_time():
    row = {
        "time": [0, 4, 6, 65],
        "targets": {"I": [1, 16, 36, 40]},
        "inputs": {trial.previous.prior.base.MEAL: [1, 0, 0, 0]},
    }
    terms = weights.contrasts([row], "late")
    vals = [
        np.asarray(w) @ np.asarray(row["targets"]["I"])[indices]
        for _, indices, w in terms
    ]
    assert vals == [40, 14]
    with pytest.raises(ValueError, match="objective"):
        weights.contrasts([row], "test")


def test_nomination_and_selection_protect_each_target():
    misses = dict.fromkeys(
        ("timing", "rise", "endpoint", "late_change", "peak_list"), 0
    )
    assert trial.options([misses]) == ["baseline"]
    assert trial.options([misses | {"endpoint": 1}, misses]) == ["baseline", "late"]
    base = {
        "target_nmse": {"Gp": 1.0, "I": 1.0, "U": 1.0},
        "complete_with_peaks": [],
        "failures": misses | {"late_change": 1},
        "nmse": 1.0,
    }
    good = base | {"complete_with_peaks": ["train_a"], "failures": misses}
    metrics = {"baseline": base, "late": good}
    assert trial.select(metrics, metrics) == "late"
    bad = good | {"target_nmse": good["target_nmse"] | {"U": 1.11}}
    assert trial.select(metrics, metrics | {"late": bad}) == "baseline"
