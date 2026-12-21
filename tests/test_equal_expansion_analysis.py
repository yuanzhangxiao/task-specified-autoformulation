"""Pair by law rather than treating seeds or time samples as independent."""

import numpy as np
import pytest

from scripts.equal_expansion import analysis


def test_stratification_and_paired_difference():
    groups = ["a", "b", "a", "c", "b"]
    ids = analysis.paired_indices(groups)
    assert ids.shape == (10000, 5)
    assert np.isin(ids[:, :2], [0, 2]).all()
    assert np.isin(ids[:, 2:4], [1, 4]).all()
    assert (ids[:, -1] == 3).all()
    assert np.array_equal(ids, analysis.paired_indices(groups))
    x = np.array([1, 2, 8, 3, 2])
    y = x - np.array([1, 0, 1, 0, 0])
    s = analysis.difference(x, y, ids)
    assert s["difference"] == 0.4
    assert s["interval"] == [0.4, 0.4]
    assert s["omission_range"] == [0.25, 0.5]
    assert s["numerical"] == s["practical"] == [0, 3, 2]


def test_material_changes_and_orientation():
    x = np.array([1e-4, 1e-4, 0.9, 1.04, 1.06])
    y = np.array([1.1e-4, 3e-4, 1, 1, 1])
    assert analysis.counts(x, y, False) == [3, 0, 2]
    assert analysis.counts(x, y, True) == [2, 2, 1]
    with pytest.raises(ValueError):
        analysis.counts(x, y[:-1], False)
    with pytest.raises(ValueError):
        analysis.counts(x, -y, False)
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.analyze({"a": {"draws": {"1": 0}}}, {"calls": 4})
