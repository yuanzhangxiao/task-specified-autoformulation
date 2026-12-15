"""The pointwise probe constrains actual post-initial residuals in native units."""

import numpy as np
import pytest

from scripts.check_readout_overshoot import fit


@pytest.mark.parametrize("sign", [-1, 1])
def test_band_is_two_sided_and_does_not_score_initial_or_removal_rows(sign):
    x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 100.0])
    design = np.column_stack([np.ones(len(x)), x])
    offset = np.ones(len(x))
    y = np.array([[100.0, 4.0, 6.0], [100.0, 4.0 + sign, 6.0 + sign]])
    gains, loss = fit(design, offset, y, 2.0, np.array([1.0, 1.0]), {0: 0.25})
    assert gains == pytest.approx([1.0 + 0.25 * sign, 2.0])
    assert loss == pytest.approx([0.25**2 / 4, 0.75**2 / 4])


def test_reject_invalid_or_unattainable_band():
    a = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([[1.0, 3.0, 4.0]])
    args = a, np.ones(3), y, 1.0, np.ones(1)
    for limits in ({}, {1: 1}, {0: -1}, {0: np.nan}):
        with pytest.raises(ValueError, match="limits"):
            fit(*args, limits)
    with pytest.raises(ArithmeticError):
        fit(a, np.ones(3), np.array([[1.0, 0.0, 0.0]]), 1.0, np.ones(1), {0: 0.1})
