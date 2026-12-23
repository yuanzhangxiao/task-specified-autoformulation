"""No incomplete experiment can be mistaken for the full registered comparison."""

import pytest

from scripts.ordered_assessment import scale_study


def test_small_study(tmp_path):
    r = scale_study.run(tmp_path, smoke=True)
    assert r == scale_study.run(tmp_path, smoke=True)
    assert r["independent"] == 12
    with pytest.raises(ValueError, match="registered"):
        scale_study.checked(tmp_path, r["receipt"])
