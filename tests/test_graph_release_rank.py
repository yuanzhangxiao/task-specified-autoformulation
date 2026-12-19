"""Finite null and power calculations independent of the graph search."""

from itertools import permutations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import beta

from scripts.graph_release import projection, rank


@pytest.mark.parametrize("n,k", [(6, 1), (6, 3), (5, 4), (2, 1)])
def test_permutation_size_and_null_cost(n, k):
    r = rank.Plan(n, k)
    sample = [rank.stop(r, a[0], a[1:]) for a in permutations(range(n))]
    p = r.performance()
    np.testing.assert_allclose(
        np.mean(sample, axis=0), [p["size"], p["mean_simulations_null"]]
    )
    a = k / n
    ref = quad(lambda u: beta.pdf(u, k, n - k) * min(1, u / a), 0, 1, points=[a])[0]
    assert p["oracle_power_fraction_lower"] == pytest.approx(ref)


def test_stopping_is_pathwise_identical_to_full_rank_with_ties():
    rng = np.random.default_rng(12)
    scores = rng.integers(-4, 4, 1000)
    for k in [1, 2, 7, 19]:
        p = rank.Plan(20, k)
        ref = rng.integers(-4, 4, 19)
        d, used = rank.batch(p, scores, ref)
        expected = ((ref[None, :] >= scores[:, None]).sum(axis=1) + 1) <= k
        np.testing.assert_array_equal(expected, d)
        for i, s in enumerate(scores):
            assert rank.stop(p, s, iter(ref)) == (d[i], used[i])
            with pytest.raises(ValueError, match="Insufficient"):
                rank.stop(p, s, ref[: used[i] - 1])


def test_projected_test_is_invariant_to_group_means():
    law = projection.Mixture(np.array([[1.0, -1.0, 4.0]]), np.zeros(1), np.ones(1))
    g = np.array([0, 0, 1])
    y = np.array([[8.0, -2.0, -124.0], [-4.0, 3.0, 93.0]])

    def run(z, group):
        return rank.local(rank.Plan(), law, group, z, np.random.default_rng(20))

    fixed, ranked, work = run(y, g)
    assert fixed.tolist() == ranked.tolist() == [True, False]
    assert work.tolist() == [3900, 100]
    shifted = run(y + np.array([2.0, 2.0, -32.0]), g)
    np.testing.assert_equal((fixed, ranked, work), shifted)
    assert not np.any(run(y, np.arange(3)))


def test_no_silent_reuse_with_different_settings():
    with pytest.raises(ValueError):
        rank.Plan(4, 0)
    with pytest.raises(ValueError):
        rank.batch(rank.Plan(), np.ones(2), np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        rank.batch(rank.Plan(), np.ones(2), np.ones(1))
    assert rank.stop(rank.Plan(2, 1), 2.0, [2.0 - 1e-13]) == (False, 1)
