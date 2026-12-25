"""System-level statistics, including heterogeneous error probabilities."""

from itertools import product

import numpy as np
import pytest

from scripts.fit_allocation import statistics as stats


def test_kl_inversion_and_heterogeneous_coverage():
    assert stats.upper_risk(0, 7) == pytest.approx(1 - 0.05 ** (1 / 7))
    assert stats.upper_risk(7, 7) == 1
    ps = np.linspace(0.2, 0.94, 9)
    miss = 0.0
    for x in product((0, 1), repeat=len(ps)):
        if stats.upper_risk(sum(x), len(x)) < ps.mean():
            miss += np.prod(np.where(x, ps, 1 - ps))
    assert miss <= 0.05
    with pytest.raises(ValueError):
        stats.upper_risk(4, 3)


def test_resample_pairs_within_strata():
    s = stats.stratified(["a", "b", "b", "a"], 200)
    assert np.array_equal(s, stats.stratified(["a", "b", "b", "a"], 200))
    assert set(np.unique(s[:, :2])) == {0, 3}
    assert set(np.unique(s[:, 2:])) == {1, 2}
    x = stats.paired([1, 2, 3, 4], [2, 3, 4, 5], s)
    assert x["ci"] == [-1, -1] and x["lower"] == 4
    assert stats.paired([0.00101], [0.001])["tie"] == 1
    with pytest.raises(ValueError):
        stats.paired([1, 2], [1])
    with pytest.raises(ValueError):
        stats.interval([1.0, 2.0], s)


def test_sensor_aggregation():
    rows = [
        {"group": "a", "system": "n", "output": k, "seed": s}
        for k in (0, 1, 2)
        for s in (14, 25)
    ]
    assert len(list(stats.by_system(rows))) == 1
    with pytest.raises(ValueError):
        list(stats.by_system(rows[:-1]))
