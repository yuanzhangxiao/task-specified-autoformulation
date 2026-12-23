"""Illustrations choose interventions by the design only."""

import numpy as np
import pytest

from scripts.ordered_assessment import audit, illustrate


def test_choose_match_before_raw_amplitude():
    x = np.zeros((3, 2, 4))
    x[0, 0, 2] = 1.0
    x[2, 1, 3] = 1.0
    x[2, 0, 2] = 10.0
    assert illustrate.pair(x, 0) == (0, 1, True)
    x[1, 1, 1] = 0.2
    assert not illustrate.pair(x, 0)[2]
    assert not illustrate.pair(np.zeros_like(x), 1)[2]


def test_audit_transitions():
    assert audit.transitions([0, 1, 2], [1, 1, 1]) == [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
    with pytest.raises(ValueError):
        audit.transitions([1, 2], [0, 3])
