"""Keep near ties, missing signals and reversed early departures separate."""

import numpy as np
import pytest

from scripts.joint_admission.shape_compare import _compare_shape


def test_missing_and_reversed_sign():
    x = np.array([0.0, 0.3, 0.7, -0.2, 0.1])
    time = list(range(5))
    missing = _compare_shape(x, np.zeros(5), time, 1.0, 1e-6)
    assert missing["label"] == "absent" and missing["normalized_lag"] is None
    assert missing["half_flip"] is None and missing["magnitude_error"] == 0.7
    changed = _compare_shape(x, np.array([0.0, 0.02, -0.7, 0.5, 1.0]), time, 2.0, 0.0)
    assert changed["label"] == "reversed" and changed["winning_sign"] == "same"
    assert changed["steps"] == 2 and changed["normalized_lag"] == 0.5
    assert changed["clear_half_flip"]
    assert changed["early_error"] == 0 and changed["late_error"] == pytest.approx(0.4)
    tie = _compare_shape(x, np.array([0.0, 1.0, 0.7, -1.0, 0.3]), time, 1.0, 0.0)
    assert tie["predicted"]["index"] == 1
    assert tie["predicted"]["near_tie"] and tie["clear_half_flip"] is None
    with pytest.raises(ValueError):
        _compare_shape(x + 1, x, time, 1.0, 0.0)
