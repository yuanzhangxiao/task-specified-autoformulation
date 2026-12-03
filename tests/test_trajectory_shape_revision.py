"""Whole-event measurements, training-only diagnosis and protected revision choice."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.trajectory_shape_revision import (
    diagnose,
    measure_shape,
    select_revision,
)

T = np.arange(101)
PEAK = 4 * np.sin(T * np.pi / 100)


def _panels(offset):
    return [f"train_{offset + i:03d}" for i in range(3)]


def _records(ids, y, p):
    return {e: measure_shape(T, y, p, 2.0) for e in ids}


def test_centering_and_unit_conversion_preserve_turns_and_shape_errors():
    y = 4 * np.sin(T * 2 * np.pi / 100)
    p = 0.05 * y
    scores = measure_shape(T, y, p, 2.0)
    translated = measure_shape(T + 1000, 3 * y + 370, 3 * p + 370, 6.0)
    assert scores["features"] == translated["features"]
    assert scores["nmse"] == pytest.approx(translated["nmse"])
    assert [v["kind"] for v in scores["witnesses"]["observed_turns"]] == [
        "peak",
        "valley",
    ]
    assert not scores["features"]["excursion"]
    assert not scores["features"]["turn_count"]
    assert scores["features"]["turn_timing"] is False
    assert not scores["joint_pass"]


def test_signed_interior_plateau_uses_physical_time_and_ignores_boundary():
    time = [0, 1, 3, 7, 7.5, 8, 12]
    y = [9, 1, 3, 3, 3, 1, -4]
    row = measure_shape(time, y, y, 1)
    assert row["witnesses"]["observed_turns"] == [
        {"kind": "valley", "time": 1, "level": 1},
        {"kind": "peak", "time": 5.25, "level": 3},
    ]
    assert row["joint_pass"]
    assert row["features"]["late_change"] is None  # Only one sample in the tail.


def test_monotone_and_quiet_events_check_spurious_turns_and_levels():
    assert measure_shape(T, T, T, 1)["features"]["turn_timing"] is None
    quiet = np.ones(101)
    oscillating = quiet + np.sin(T * 2 * np.pi / 50)
    fail = measure_shape(T, quiet, oscillating, 1)
    assert fail["features"]["quiet_level"] is False
    assert fail["features"]["turn_count"] is False
    assert fail["features"]["excursion"] is None
    assert measure_shape(T, quiet, quiet, 1)["joint_pass"]
    stable = np.minimum(T / 20, 2.0)
    stable_bad = stable + np.maximum(0, (T - 80) / 100)
    assert not measure_shape(T, stable, stable_bad, 1)["features"]["stable_tail"]


def test_pure_timing_and_pure_level_errors_are_distinguished():
    y = np.maximum(0, 5 - np.abs(T - 50))
    shifted = np.maximum(0, 5 - np.abs(T - 57))
    row = measure_shape(T, y, shifted, 1)
    assert row["features"]["turn_timing"] is False
    assert row["features"]["turn_magnitude"] is True
    small = measure_shape(T, y, y / 2, 1)
    assert small["features"]["turn_timing"] is True
    assert small["features"]["turn_magnitude"] is False


@pytest.mark.parametrize(
    ("time", "values", "scale"),
    [
        ([0, 1], [0, 1], 1),
        ([0, 2, 1], [1, 2, 3], 1),
        ([0, 1, 2], [1, 2, np.nan], 1),
        ([0, 1, 2], [1, 2, 3], 0),
    ],
)
def test_invalid_measurement(time, values, scale):
    with pytest.raises(ValueError):
        measure_shape(time, values, values, scale)


def test_repeated_failures_identify_equation_and_protect_another_output():
    a, b = _panels(0), _panels(3)
    quiet = np.ones_like(T)
    discovery = {"y": _records(a, PEAK, PEAK / 30), "q": _records(a, quiet, quiet)}
    issue = diagnose(discovery)
    assert (issue["target"], issue["feature"]) == ("y", "excursion")
    original = {"y": _records(b, PEAK, PEAK / 30), "q": _records(b, quiet, quiet)}
    correct = {"y": _records(b, PEAK, PEAK), "q": _records(b, quiet, quiet)}
    damaging = deepcopy(correct)
    damaging["q"][b[-1]] = measure_shape(T, quiet, quiet + 1, 2)
    one_win = deepcopy(original)
    one_win["y"][b[0]] = correct["y"][b[0]]
    partial = deepcopy(correct)
    partial["y"].pop(b[0])
    choices = {
        "parent": original,
        "correct": correct,
        "damaging": damaging,
        "one": one_win,
        "partial": partial,
    }
    result = select_revision("parent", choices, issue)
    assert result["selected"] == "correct"
    comp = result["comparisons"]
    assert not comp["damaging"]["eligible"]
    assert {"target": "q", "event": b[-1], "feature": "quiet_level"} in comp[
        "damaging"
    ]["lost"]
    assert not comp["one"]["eligible"] and comp["one"]["fixed_events"] == [b[0]]
    assert not comp["partial"]["eligible"]


def test_nonreplication_discovery_overlap_and_validation_event_guard():
    a = _panels(0)
    only = {"A": _records(a[:1], PEAK, PEAK / 30)}
    assert diagnose(only)["target"] is None
    valid = {"A": _records(a, PEAK, PEAK / 30)}
    result = diagnose(valid)
    with pytest.raises(ValueError, match="different training"):
        select_revision("parent", {"parent": valid}, result)
    with pytest.raises(ValueError, match="train_"):
        diagnose({"A": {"val_000": valid["A"][a[0]]}})


def test_nmse_degradation_blocks_edit_even_if_parent_passes_are_preserved():
    first, second = _panels(0), _panels(3)
    diagnosis = diagnose({"X": _records(first, PEAK, PEAK / 30)})
    parent = {"X": _records(second, PEAK, PEAK / 30)}
    candidate = {"X": _records(second, PEAK, PEAK)}
    # Simulate a remaining unmeasured discrepancy in the error metric.
    for e in second:
        candidate["X"][e]["nmse"] = parent["X"][e]["nmse"] + 0.05
    result = select_revision(
        "parent", {"parent": parent, "child": candidate}, diagnosis
    )
    assert result["selected"] == "parent"
    row = result["comparisons"]["child"]
    assert not row["nmse_guard_passed"]


def test_selects_repeated_late_recovery_error_and_protects_correct_peak():
    truth = np.interp(T, [0, 40, 80, 100], [0, 10, 4, 0])
    late = np.interp(T, [0, 40, 80, 100], [0, 10, 1, 0])
    early_peak = np.interp(T, [0, 25, 80, 100], [0, 10, 4, 0])
    issue = diagnose({"Y": _records(_panels(0), truth, late)})
    assert (issue["target"], issue["feature"]) == ("Y", "late_change")
    ids = _panels(3)
    variants = {
        "parent": {"Y": _records(ids, truth, late)},
        "shift_peak": {"Y": _records(ids, truth, early_peak)},
        "fix_tail": {"Y": _records(ids, truth, truth)},
    }
    chosen = select_revision("parent", variants, issue)
    assert chosen["selected"] == "fix_tail"
    tradeoff = chosen["comparisons"]["shift_peak"]
    assert tradeoff["fixed_events"] == ids
    assert [v["feature"] for v in tradeoff["lost"]] == ["turn_timing"] * len(ids)
