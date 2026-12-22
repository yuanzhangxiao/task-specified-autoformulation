"""Sensitivity to a competing early turn, invariant to vertical origin and sign."""

import numpy as np
import pytest

from scripts.feature_revision import turns
from scripts.protected_rehearsal.shapes import trace


@pytest.mark.parametrize(("polarity", "label"), [(1, "high"), (-1, "low")])
def test_already_matching_dip_under_competing_rise(polarity, label):
    t = np.arange(50.0)
    obs = np.interp(t, [0, 24, 31, 40, 49], [0, 7, 6, 10, 0])

    def check(heights):
        pred = np.interp(t, [0, 6, 13, 24, 31, 40, 49], heights)
        y, x = [polarity * q + 352.0 for q in (obs, pred)]
        tests = trace(t, y, x, 2.0)
        return turns.inspect(t, y, x, 2.0, tests)[label + "_pattern"]

    hidden = check([0, 4, 1, 7, 6, 10, 0])
    assert not hidden["strongest"] and hidden["any"]
    assert hidden["choices"][1]["times"] == [24, 31, 40]
    true = check([0, 2, 1.5, 7, 6, 10, 0])
    assert true["strongest"] and true["any"]
    assert not check([0, 2, 1.5, 4, 6, 10, 0])["any"]
    assert not check([0] * 7)["any"]


def test_no_spurious_pattern_on_linear_trend():
    t = np.arange(21.0)
    assert not turns.inspect(t, t, -t, 2.0, trace(t, t, -t, 2.0))
