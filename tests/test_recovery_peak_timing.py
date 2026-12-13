"""Absolute T2 peak evidence requires multiple fitting doses and usable peaks."""

import json

import numpy as np
import pytest

from autoformalism.research.recovery_peak_timing import INFUSION, MEAL, timing


def _event(i, grams=90, onset=0, error=-15):
    time = np.arange(0.0, 131, 5)
    t = time - onset
    observed = {"I": (100 - abs(t - 60)).tolist()}
    row = {
        "trajectory_id": f"train_{i}",
        "time": time.tolist(),
        "targets": observed,
        "auxiliaries": {},
        "covariates": {},
        "inputs": {
            MEAL: (grams / 5 * (t == 5)).tolist(),
            INFUSION: np.zeros_like(t).tolist(),
        },
    }
    curve = {
        "trajectory_id": row["trajectory_id"],
        "time": time.tolist(),
        "observed": observed,
        "predicted": {"I": (100 - abs(t - 60 - error)).tolist()},
    }
    return row, curve


def _score(*events):
    rows, curves = zip(*events, strict=True)
    result = timing(list(rows), list(reversed(curves)))
    assert result == timing(list(reversed(rows)), list(curves))
    json.dumps(result, allow_nan=False)
    return result


def test_clock_time_signed_error_and_one_vote_per_dose():
    a, b = _event(0), _event(1, onset=40, error=-25)
    result = _score(a, b)
    assert result["early_groups"] == 1 and not result["recurring_early"]
    shifted = result["events"]["train_1"]
    assert shifted["observed_time"] == 100 and shifted["predicted_time"] == 75
    assert shifted["meal_g"] == 90 and shifted["meal_onset_min"] == 40
    assert shifted["error_minutes"] == -25 and shifted["early"]
    assert result["median_error_minutes"] == -20
    assert result["groups"][shifted["group_id"]]["events"] == ["train_0", "train_1"]
    c, d = _event(2, 60), _event(3, 120, error=-10)
    assert _score(a, b, c, d)["recurring_early"]
    assert not _score(a, b, c, d, _event(4, 30, error=10))["recurring_early"]
    assert not _score(a, c, d, _event(5, onset=20, error=0))["recurring_early"]


def test_no_meal_infusion_multiple_and_overlapping_meals_are_documented():
    empty, infusion, two, overlap = [_event(i) for i in range(4)]
    empty[0]["inputs"][MEAL][1] = 0
    infusion[0]["inputs"][INFUSION][3] = 0.35
    two[0]["inputs"][MEAL][8] = 9
    overlap[0]["inputs"][MEAL][2] = 9
    report = _score(empty, infusion, two, overlap)
    assert report["eligible_groups"] == 0 and report["median_error_minutes"] is None
    assert [r["reason"] for r in report["events"].values()] == [
        "no_meal",
        "infusion",
        "multiple_meals",
        "ambiguous_meal",
    ]


@pytest.mark.parametrize("issue", ["tied", "boundary", "small"])
def test_absent_forecast_peak_cannot_shrink_the_denominator(issue):
    a, b = _event(0), _event(1, onset=40)
    p = np.array(a[1]["predicted"]["I"])
    values = {
        "tied": np.ones_like(p),
        "boundary": np.arange(len(p)),
        "small": p / 100,
    }[issue].tolist()
    a[1]["predicted"]["I"] = values
    report = _score(a, b)
    assert report["eligible_groups"] == 1 and report["measured_groups"] == 0
    assert report["early_groups"] == 0
    assert report["events"]["train_0"]["reason"] == "predicted_" + issue
    a[0]["targets"]["I"] = values
    assert _score(a)["eligible_groups"] == 0


def test_fail_closed_on_mismatched_ids_samples_or_predictions():
    row, curve = _event(0)
    for other in (
        curve | {"trajectory_id": "train_1"},
        curve | {"time": [0]},
        curve | {"observed": {"I": [42]}},
        curve | {"predicted": {"I": [np.nan] * len(curve["time"])}},
    ):
        with pytest.raises(ValueError):
            timing([row], [other])
    with pytest.raises(ValueError, match="one replay"):
        timing([row], [curve, curve])
    with pytest.raises(ValueError, match="train trajectory"):
        timing([row | {"trajectory_id": "val_0"}], [curve | {"trajectory_id": "val_0"}])
