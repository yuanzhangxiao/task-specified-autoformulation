"""The unforced recovery tail can exclude a whole range of decay factors."""

import numpy as np
import pytest

from autoformalism.research.insulin_tail_bound import TailBound


@pytest.mark.parametrize("a,b", [(0.8, 0.8), (0.7, 0.91), (0.99, 0.5), (0, 0), (1, 1)])
def test_feasible_recurrence_is_never_excluded(a, b):
    y = [1.0, 3.0]
    for _ in range(48):
        y.append(0.12 + (a + b) * y[-1] - a * b * y[-2])
    proof = TailBound(y, 1e-7)
    assert not proof.excludes(a, a, b, b)
    assert not proof.excludes(0, a, b, 1)


def test_small_box_excluded_and_invalid_inputs_rejected():
    t = np.arange(150)
    y = 10 + 3 * np.power(0.93, t) - 1.5 * np.power(0.87, t)
    proof = TailBound(y, 0.1)
    assert proof.excludes(0.47, 0.48, 0.49, 0.5)
    assert not proof.excludes(0.47, 0.93, 0.49, 0.87)
    with pytest.raises(ValueError):
        proof.excludes(0, 1, -0.1, 1)
    with pytest.raises(ValueError):
        TailBound([1.0, np.inf] * 10, 1)
