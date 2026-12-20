"""Exhaustive checks of local order and the bounds used for screening."""

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from scripts.graph_family import ranking


@pytest.mark.parametrize("seed", range(6))
def test_matches_exhaustive_restricted_linear_fits(seed):
    rng = np.random.default_rng(seed)
    n = 5
    k = 19
    r = rng.normal(size=25)
    a = rng.normal(size=(len(r), n))
    a[:, 0] = a[:, 2] + 1e-12
    z = rng.normal(size=(len(r), k))
    z[:, 0] = 0
    z[:, 3] = a[:, 1]
    lo = -rng.uniform(0.01, 1, n)
    hi = rng.uniform(0.01, 1, n)
    lo[2] = hi[3] = 0
    keys = tuple(f"k{i}" for i in range(k))
    result = ranking.shortlist(r, a, z, lo, hi, keys)
    exact = []
    for key, col in zip(keys, z.T, strict=True):
        mat = np.vstack([np.c_[a, col], np.sqrt(result["ridge"]) * np.eye(n + 1)])
        b = -np.r_[r, np.zeros(n + 1)]
        fit = lsq_linear(
            mat, b, bounds=(np.r_[lo, -1], np.r_[hi, 1]), method="bvls", tol=1e-14
        )
        loss = 2 * fit.cost
        exact.append((loss, key))
        assert result["lower"][key] <= loss + 1e-10
        if key in result["fits"]:
            assert result["fits"][key]["loss"] == pytest.approx(loss, abs=1e-10)
    assert result["chosen"] == [key for _, key in sorted(exact)[:2]]
    assert max(result["local_gap"]) < 1e-9


def test_skip_many_easy_directions_and_allow_tied_order():
    r = np.array([1.0, 0.0, 0.0, 0.0])
    a = np.array([[0.0, 1.0, 0.0, 0.0]]).T
    z = np.column_stack([r, r, a[:, 0], a[:, 0]])
    out = ranking.shortlist(r, a, z, np.zeros(1), np.ones(1), ("c", "b", "a", "d"))
    assert out["chosen"] == ["b", "c"] and out["solved"] == 2
    with pytest.raises(ValueError):
        ranking.shortlist(r, a, z, np.zeros(1), np.zeros(1), ("a",) * 4)
