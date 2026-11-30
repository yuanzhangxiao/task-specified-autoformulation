"""Cost measurement and deterministic checkpoint behavior."""

import pytest

from scripts import measure_evidence_action_costs as costs


def test_one_fit_charged_once_for_either_selection_rotation():
    fits = [
        (
            0.8,
            {
                "fit_seconds": 5,
                "archive_fit_seconds": 4,
                "selection": [{"seconds": 1}, {"seconds": 5}],
            },
        ),
        (0.8, {"fit_seconds": 4, "archive_fit_seconds": 3, "selection": []}),
    ]
    s = costs.ratio_summary(fits)
    assert s["unique_fits"] == 2
    assert s["median_local_selection_seconds"] == 1.5
    assert s["observed_break_even_range"] == pytest.approx([0.1, 0.2])
    assert s["median_break_even_probability"] == pytest.approx(0.15)
    with pytest.raises(ValueError, match="Invalid measured time"):
        costs.ratio_summary([(-1, fits[0][1])])


def test_repeat_requires_equal_answers(monkeypatch):
    monkeypatch.setattr(costs, "REPEATS", 3)
    answer, timings = costs._repeat(lambda: ["same"])
    assert answer == ["same"] and len(timings) == 3
    assert all(s >= 0 for s in timings)
    seq = iter([1, 1, 2])
    with pytest.raises(ValueError, match="Nondeterministic"):
        costs._repeat(lambda: next(seq))


def test_resume_seals_action_and_requires_identical_identity(tmp_path):
    def miss():
        raise AssertionError("Cached action was called")

    first = costs._resume(tmp_path, "panel/screen", "abc", lambda: {"seconds": 1})
    assert costs._resume(tmp_path, "panel/screen", "abc", miss) == first
    with pytest.raises(ValueError, match="Different timing identity"):
        costs._resume(tmp_path, "panel/screen", "def", miss)
