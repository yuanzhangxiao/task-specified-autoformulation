"""Adaptive posterior bounds must enclose the exhaustive comparison."""

from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from scripts.search_certificate import bounded_scan, omission_limit, probability_bounds


def test_scan_adaptive_enclosure_all_events():
    rng = np.random.default_rng(288)
    for n in [2, 5, 8]:
        for _ in range(25):
            logp = rng.normal(size=n)
            upper = -rng.exponential(9, size=n) - 10000
            actual = upper - rng.exponential(2, size=n)
            reads = []

            def exact(j, seen=reads, x=actual):
                seen.append(j)
                return x[j]

            r = bounded_scan(logp, upper, exact, 0.02)
            assert r["indices"] == reads
            tv = abs(np.array(r["weights"]) - softmax(logp + actual)).sum() / 2
            assert tv <= r["error_bound"] + 1e-12 <= 0.02 + 1e-11
            np.testing.assert_allclose(
                bounded_scan(logp, upper, actual.__getitem__, 0.0)["weights"],
                softmax(logp + actual),
            )


def test_interval_extremes_and_joint_claim():
    p = np.log([0.3, 0.1, 0.6])
    lo = np.log([0.3, 0.2, 0.1])
    hi = np.log([1, 0.4, 0.2])
    labels = np.array([True, True, False])
    vals = [
        softmax(p + row)[labels].sum() for row in product(*zip(lo, hi, strict=True))
    ]
    assert probability_bounds(labels, p, lo, hi) == pytest.approx(
        (min(vals), max(vals))
    )
    assert probability_bounds(labels, p, lo * 0 - np.inf, hi) == (0.0, 1.0)
    assert omission_limit(0.01, 0.05) == pytest.approx(0.04 / 0.99)
    assert omission_limit(0.051, 0.05) is None


def test_bad_bound_and_impossible_observation():
    with pytest.raises(ValueError, match="violated"):
        bounded_scan([0], [-1], lambda _: 0, 0.05)
    with pytest.raises(ValueError, match="vanished"):
        bounded_scan([0], [0], lambda _: -np.inf, 0.05)
    with pytest.raises(ValueError, match="Impossible"):
        probability_bounds([True], [0], [-np.inf], [-np.inf])
    with pytest.raises(ValueError):
        probability_bounds([False], [0], [1], [0])


def test_decision_scan_matches_exhaustive_and_withholds_ties():
    from scripts.search_certificate import decision_scan

    rng = np.random.default_rng(4152)
    for n in [3, 11, 100]:
        for _ in range(22):
            p = rng.normal(size=n)
            cap = -rng.exponential(8, size=n)
            ll = cap - rng.exponential(size=n)
            truth = rng.random(n) < 0.6
            risk = float(rng.uniform(0.02, 0.98))
            result = decision_scan(truth, p, cap, ll.__getitem__, risk)
            assert 1 <= result["count"] <= n
            assert result["challenge"] == bool(softmax(p + ll)[truth].sum() <= risk)
    tie = decision_scan([True, False], [0, 0], [0, 0], lambda _: 0, 0.5)
    assert tie["challenge"] is None
    with pytest.raises(ValueError, match="upper bound"):
        decision_scan([True], [0], [-1], lambda _: 0, 0.5)


def test_guard_covers_each_row_under_bad_prior_and_weaker_bounds():
    from scripts.search_certificate import retain_cells

    # Columns are normalized observation laws on three outcomes.
    laws = np.array([[0.01, 0.94, 0.5], [0.01, 0.05, 0.2], [0.98, 0.01, 0.3]])
    prior = np.array([0.0, 0.99, 0.01])
    q = np.log(laws @ prior)
    keep = retain_cells(q, np.log(laws), 0.05)
    assert not keep[0, 0] and ((laws * ~keep).sum(0) <= 0.05).all()
    assert np.all(keep <= retain_cells(q - 1, np.log(laws) + 1, 0.05))
    assert retain_cells(-np.inf, np.array([-np.inf, 0]), 0.05).all()
    with pytest.raises(ValueError):
        retain_cells(q[:2], np.log(laws), 0.05)
