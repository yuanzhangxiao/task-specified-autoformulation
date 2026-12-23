"""Independent small-grid integer programming and Gaussian score checks."""

import itertools

import numpy as np
import pytest
from scipy.stats import binom, multivariate_normal

from scripts.ordered_assessment import bank, geometry, ordered, predictive
from tests.test_ordered_assessment_bank import design


def _exhaustive(c, h):
    # 3 x 3 table, k=1. Enumerate all feasible assignments including empty cells.
    best = 0.0
    for count in range(4):
        for chosen in itertools.combinations(range(9), count):
            for depth in itertools.product((1, 2), repeat=count):
                if len(
                    {i // 3 for i, j in zip(chosen, depth, strict=True) if j == 2}
                ) < depth.count(2):
                    continue
                reward = sum(
                    c[i // 3] + j * h.flat[i]
                    for i, j in zip(chosen, depth, strict=True)
                )
                best = max(best, reward)
    return best


def test_joint_optimum_and_exchangeability_budgets():
    grid = ordered.Grid(3, 1 / 3)
    rng = np.random.default_rng(762)
    gains = []
    for _ in range(20):
        c, h = rng.random(3), rng.random((3, 3))
        optimal, ordinary = ordered.allocation(grid, np.log(c), np.log(h))
        scores = []
        for a in (optimal, ordinary):
            assert (a >= 1).sum() <= 3 and np.all((a == 2).sum(axis=1) <= 1)
            scores.append(((a > 0) * c[:, None] + a * h).sum())
        assert scores[0] == pytest.approx(_exhaustive(c, h))
        gains.append(scores[0] - scores[1])
    assert min(gains) > -1e-10 and max(gains) > 0.001


def test_probability_bound_and_ties():
    grid = ordered.Grid(200)
    assert grid.guarantee() == pytest.approx(0.68350184824)
    x = np.arange(grid.size)
    c = binom.pmf(x, grid.size - 1, grid.alpha) @ np.minimum(1, grid.capacity / (x + 1))
    assert grid.guarantee() == pytest.approx(c * c)
    assert not np.any(ordered.allocation(grid, np.zeros(200), np.zeros((200, 200))))
    for args in ((21, 0.025), (0, 0.1), (2, 1), (2, 0)):
        with pytest.raises(ValueError):
            ordered.Grid(*args)
    with pytest.raises(ValueError):
        ordered.allocation(grid, np.zeros(200), np.array([np.nan]))


@pytest.mark.parametrize(
    "dims", [(4, 2, 0), (1, 8, 0), (0, 5, 0), (2, 4, 2), (3, 15, 1)]
)
def test_compressed_ratio_equals_direct_gaussian(dims):
    n, p, k = dims
    rng = np.random.default_rng(3)
    linear = rng.normal(size=(n, p))
    pos = rng.normal(size=p)
    trial = predictive.Ratio.build(linear)
    x = rng.normal(size=(4, n - k))
    y = rng.normal(size=(16, k)) if k else None
    scores = trial.scores(pos, x, y)
    if n == 0:
        assert np.array_equal(scores, np.zeros(4))
        return
    a = np.column_stack([np.repeat(x, 4, axis=0), y]) if k else x
    cov = np.eye(n) + linear @ linear.T
    expected = multivariate_normal.logpdf(a, mean=linear @ pos, cov=cov)
    expected -= multivariate_normal.logpdf(a, mean=np.zeros(n), cov=np.eye(n))
    assert scores.ravel() == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("bank_name", bank.MENUS)
def test_full_scores_and_decision_unchanged_by_common_offsets(bank_name):
    d = design()
    m = bank.Bank.prepare(d, bank_name)
    g = geometry.build(d.b, 0)
    test = predictive.Test.prepare(m, g, ordered.Grid(40), 0.1)
    noise = np.random.default_rng(5)
    pos, w = m.issue(noise.normal(size=15))
    b = noise.normal(size=15)
    decision = test.decide(b, pos, w, np.random.default_rng(91))
    other = test.decide(b + np.tile(np.arange(5), 3), pos, w, np.random.default_rng(91))
    for k in decision:
        assert decision[k] == pytest.approx(other[k], abs=1e-11)
    test0 = predictive.Test.prepare(
        m, geometry.build(d.b * 0, 0), ordered.Grid(40), 0.1
    )
    assert not test0.decide(b, pos, w, noise)["ordered"]


def test_evidence_can_challenge_absent_memory_family_but_not_silent_driver():
    d = design()
    b = d.b[:, 0, :-1].ravel() * 99
    m = bank.Bank.prepare(d, "no_memory")
    pos, w = m.issue(np.zeros_like(b))
    test = predictive.Test.prepare(m, geometry.build(d.b, 0), ordered.Grid(40), 0.1)
    assert test.decide(b, pos, w, np.random.default_rng(11))["ordered"] == 2
    with pytest.raises(ValueError):
        test.decide(np.zeros(3), pos, w, np.random.default_rng(11))
