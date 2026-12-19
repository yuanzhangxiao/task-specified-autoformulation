"""Readout lower bounds on difficult designs and post-initial event blocks."""

import numpy as np
import pytest

from scripts import affine_certificate as cert


def test_normalization_and_omitted_constraint_rows():
    x = np.ones((8, 1))
    y = np.array([[999.0, 2.0, 4.0], [-111.0, 6.0, 8.0]])
    c = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 999.0, 999.0])
    assert cert.readout_lower(x, y, c, 2.0) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        cert.readout_lower(x, y, c, 0)


def test_no_dependence_on_rank_cutoff_or_optimality(monkeypatch):
    x = np.array([[1, 1, 0], [2, 2, 0], [3, 3, 0]], float)
    b = np.array([1.0, 2.0, -3.0])
    assert cert.nonnegative_lower(x, b) == pytest.approx(14.0)
    monkeypatch.setattr(cert, "nnls", lambda x, b: (np.zeros(x.shape[1]), 0.0))
    assert cert.nonnegative_lower(x, x[:, 0]) == 0
    x[0, 1] += 1e-10
    assert cert.nonnegative_lower(x, x[:, 1] * 1e11) == 0


def test_encloses_arbitrary_feasible_trial_and_fails_closed():
    rng = np.random.default_rng(66)
    for m in (1, 3, 8):
        x = rng.random((27, m))
        y = rng.normal(size=27)
        b = cert.nonnegative_lower(x, y)
        assert 0 < b <= np.sum((x @ rng.random(m) - y) ** 2)
        assert cert.nonnegative_lower(x * 0, y) == pytest.approx(y @ y)
        assert cert.nonnegative_lower(x, x @ rng.random(m)) == 0
    with pytest.raises(ValueError):
        cert.nonnegative_lower(-x, y)
