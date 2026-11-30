from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_meal_revision_policy as report


def test_report_shades_full_piecewise_linear_pulses_including_grid_boundaries():
    assert report.meal_intervals([0, 1, 3, 5, 7, 9], [1, 0, 0, 0, 1, 0]) == [
        (0, 1),
        (5, 9),
    ]
    assert report.meal_intervals([0, 1], [0, 0]) == []


def test_report_rejects_a_different_frozen_choice(tmp_path: Path):
    sealed_write(tmp_path / "choices.json", {"episodes": []})
    sealed_write(tmp_path / "summary.json", {"choices_sha256": "different"})
    with pytest.raises(ValueError, match="different set"):
        report.report(tmp_path)
