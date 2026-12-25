"""Cross-check paired expectations against all reassignments, including duplicates."""

from itertools import permutations

import numpy as np
import pytest

from scripts.fit_allocation import exchange


def brute(actions, costs):
    def value(perm):
        return np.mean([costs[i, j] for i, j in enumerate(perm)])

    return value(actions) - np.mean([value(z) for z in permutations(actions)])


def test_schedule_feedback_vs_all_reassignments():
    ids = np.array([0, 1, 0, 1])
    m = np.array([[2, 4, 5], [6, 1, 5], [0, 9, 5], [0, 8, 5]], float)
    idx = np.array([[0, 0, 0, 3], [1, 2, 3, 3], [2, 2, 0, 0], [0, 1, 2, 3]])
    v, f = exchange.paired(ids, m, idx)
    assert v == pytest.approx(brute(ids, m))
    for x, r in zip(idx, f, strict=True):
        assert r == pytest.approx(brute(ids[x], m[x]))
    assert exchange.paired([1, 1, 1, 1], m)[0] == 0
    with pytest.raises(ValueError):
        exchange.paired(ids, m[:, :1])
    with pytest.raises(ValueError):
        exchange.paired(ids, m, idx[:, 1:])


def test_no_sensors_as_independent_units():
    record = {"group": "shared", "system": "test", "output": 0}
    with pytest.raises(ValueError):
        exchange.summarize([record, record])
