from pathlib import Path

import numpy as np
import pytest

from scripts.transfer_hybrid import records as r


def sample(n=5):
    x = np.arange(48 * n, dtype=float).reshape(n, 24, 2)
    return r.Sample(x, x[:, :, 0].copy())


def test_only_estimation_data_reach_the_input(tmp_path: Path):
    s = sample(8)
    groups = np.repeat([0, 1], 4)
    a, other = r.Training(s, groups, "signal", 0.1).split()
    assert np.array_equal(a.x, s.x[[0, 1, 2, 4, 5, 6]])
    assert np.array_equal(np.flatnonzero(other[:, 0]), [3, 7])
    p = tmp_path / "trial.npz"
    pin = r.save(p, x=a.x)
    assert pin == r.save(p, x=a.x)
    with pytest.raises(ValueError):
        r.save(p, x=s.x)
    with pytest.raises(ValueError):
        r.load(p, "7" * 64, "x")
    with pytest.raises(ValueError):
        r.load(p, pin, "x", "y")
    req = r.Request(*r.load(p, pin, "x"), 0)
    assert not hasattr(req, "y")
    np.testing.assert_equal(req.x, a.x)
    assert r.sources()


def test_continuation_and_bad_records():
    a, other = r.Training(sample(1), np.array([2]), "one", 1.0).split()
    assert a.x.shape == (1, 18, 2) and other[0, 18:].all() and other.sum() == 6
    with pytest.raises(ValueError):
        r.Request(a.x, 18)
    with pytest.raises(ValueError):
        r.Sample(a.x, np.ones(18))
    with pytest.raises(ValueError):
        r.Training(sample(2), np.array([1, 2]), "X", 1.0).split()
    with pytest.raises(ValueError):
        r.Request(a.x * np.nan, 2)
