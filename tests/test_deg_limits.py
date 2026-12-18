"""Linear bounds and whole-registry uncertainty checks."""

import numpy as np
import pytest

from scripts import deg_limits as limits


def test_minimax_and_positivity():
    fit = limits.bound(np.ones((1, 2)), np.array([1, 3]))
    assert fit["max_error_pct"] == pytest.approx(50)
    assert fit["weights"] == pytest.approx([1.5])
    assert abs(fit["gap"]) < 1e-8
    assert limits.bound(np.eye(2), np.array([1, 3]))["max_error_pct"] == 0
    with pytest.raises(ValueError):
        limits.bound(np.eye(2), np.array([1, 0]))


def test_paired_resampling():
    data = {
        "rows": {
            i: {"observed": y, "forecast": {"carry": 2 * y, "band13-mixture": y}}
            for i, y in enumerate([1.0, 3.0, 7.0])
        }
    }
    record = limits.intervals(data)
    assert record["carry"] == {"mean": -100, "lo": -100, "hi": -100}
