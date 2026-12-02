"""Test blinded example selection and signed-order accounting in the report."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_paired_peak_delays as report


def example(meal, infusion, truth, predicted):
    def pair(lag):
        return {"lag_min": lag, "Gp": {"time_min": 5}, "I": {"time_min": 4}}

    event = {"paired_peaks": {"observed": pair(truth), "forecast": pair(predicted)}}
    return {
        "time": [0, 1, 2, 3, 4],
        "inputs": {report.MEAL: meal, report.INFUSION: infusion},
        "metrics": dict.fromkeys(report.LABELS, event),
    }


def test_signed_order_and_meal_label():
    single, split, empty = [0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0] * 5
    curves = {
        "b": example(single, empty, 3, None),
        "a": example(split, empty, -4, 2),
        "c": example(single, single, 5, 2),
        "d": example(single, empty, 2, 1),
        "e": example(empty, empty, None, None),
    }
    groups = report.meal_groups(curves)
    assert groups == {"Single": ["b", "d"], "Split": ["a"], "Meal with infusion": ["c"]}
    counts, detail = report.order_tables(groups, curves)
    for expected in ("1/2", "0/1", "1/1"):
        assert expected in counts
    assert "—" in detail and "<td>-4</td>" in detail


def test_plot_requires_at_least_one_meal_only_schedule(tmp_path):
    with pytest.raises(ValueError, match="No meal-only"):
        report.profiles(tmp_path, {}, {"Meal with infusion": ["a"]})


def test_continuation_rejects_mismatched_primary(tmp_path):
    sealed_write(tmp_path / "summary.json", {"omitted": {"primary": {"a": 1}}})
    with pytest.raises(ValueError, match="different primary"):
        report.continuation_section(tmp_path, tmp_path, {"omitted": {}}, {}, {})
