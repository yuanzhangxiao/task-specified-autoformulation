"""Check which interventions count and how the forecast comparison treats ties."""

import pytest

from scripts import report_intervention_edits as report


def test_single_input_detection_is_based_only_on_supplied_signals():
    rows = {
        "train_0": {"supplied": {"x": [3, 2], "a": [1, 1]}},
        "train_1": {"supplied": {"x": [4, 4], "a": [1, 1]}},
        "train_2": {"supplied": {"x": [3, 4], "a": [1, 2]}},
    }
    assert report.isolated_events(rows, "x") == ["train_0"]
    with pytest.raises(ValueError, match="training"):
        report.isolated_events({"val_0": rows["train_0"]}, "x")


def test_better_excursion_alone_or_a_tie_is_not_a_joint_improvement():
    y = [10.0, 12.0, 12.0, 11.0]
    t = [0, 1, 3, 4]
    a = report.metrics(t, y, [10, 13, 11, 10])
    b = report.metrics(t, y, [10, 10, 12, 10])
    assert b["peak_time_error"] == 2
    assert b["range_error"] == 0 and a["range_error"] == 1
    vs_a = {"f": a}
    assert report.improves_across(["f"], {"f": b}, vs_a, ["range_error"])
    assert not report.improves_across(["f"], {"f": b}, vs_a, ["range_error", "rmse"])
    assert not report.improves_across(["f"], vs_a, vs_a, ["rmse"])
    with pytest.raises(ValueError, match="finite aligned"):
        report.metrics(t, y, [10, 12])
