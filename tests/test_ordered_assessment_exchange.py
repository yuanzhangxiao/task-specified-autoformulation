"""Permutation validity uses exchangeable events, never shuffled time samples."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from scripts.ordered_assessment import bank, exchange, simulate


def test_matching_and_history_access():
    d = simulate.design("matched")
    m = bank.Bank.prepare(d, "broad")
    cfg = exchange.settings()
    t = exchange.OrderTest.prepare(m, cfg)
    rng = np.random.default_rng(31)
    orders = t.groups.orders(cfg, rng)
    assert t.groups.size == 576 and len({tuple(e) for e in orders}) == 576
    assert np.array_equal(orders[0], np.arange(8))
    assert np.all(orders[:, :4] < 4)
    assert t.groups.full.sum() == 14 * 8 and t.groups.lag.sum() == 6 * 8
    y = rng.normal(size=128)
    modified = y.copy()
    modified[~t.groups.lag.ravel()] += rng.normal(size=(~t.groups.lag).sum())
    assert np.array_equal(
        t.contrasts(y, orders, lag=True), t.contrasts(modified, orders, lag=True)
    )
    p, w = m.issue(rng.normal(size=128))
    assert (
        t.compare(y, p, w, orders)["history_rank"]
        == t.compare(modified, p, w, orders)["history_rank"]
    )
    # Enumerating the orbit before centering gives exactly the same answers.
    batch = t.contrasts(y, orders, lag=False)
    for i in [0, 11, 575]:
        assert np.array_equal(
            batch[i],
            t.groups.center(y.reshape(8, -1)[orders[i]].ravel(), history=False),
        )


def test_orbit_capacity_and_best_overall_action_conditional_on_memory():
    rng = np.random.default_rng(2026)
    n = 11
    for _ in range(40):
        c, h, lag = rng.random((3, n))
        gate = exchange.mark(lag, 2)
        a, b, _ = exchange.allocate(np.log(c), np.log(h), lag, 2)
        assert np.sum(a > 0) == np.sum(b > 0) == 2
        assert np.all(gate[a == 2])
        utility = (c * (a > 0) + a * h).sum()
        best = max(
            sum(c[i] + h[i] * (1 + int(gate[i])) for i in pair)
            for pair in combinations(range(n), 2)
        )
        assert utility == pytest.approx(best)
    assert not exchange.mark(np.zeros(n), 2).any()
    with pytest.raises(ValueError):
        exchange.mark(np.full(n, np.nan), 2)


def test_no_information_no_permutation_or_memory():
    x = simulate.design("identical")
    m = bank.Bank.prepare(x, "broad")
    cfg = exchange.settings()
    t = exchange.OrderTest.prepare(m, cfg)
    orders = t.groups.orders(cfg, np.random.default_rng(42))
    assert t.groups.size == 1
    assert t.compare(np.zeros(128), *m.issue(np.zeros(128)), orders)["permutation"] == 0
    m = bank.Bank.prepare(simulate.design("never_returns"), "broad")
    t = exchange.OrderTest.prepare(m, cfg)
    assert not t.groups.lag.any()
    rng = np.random.default_rng(606)
    orders = t.groups.orders(cfg, rng)
    b = 20 * m.design.b[:, 0, 1:].ravel()
    p, w = m.issue(20 * m.design.a[:, 0, 1:].ravel())
    r = t.compare(b, p, w, orders)
    assert r["history_rank"] is None and r["permutation"] == 1
    with pytest.raises(ValueError, match="family"):
        exchange.OrderTest.prepare(bank.Bank.prepare(x, "small"), cfg)


def test_monte_carlo_and_run_order_equivariance():
    d = simulate.design("matched")
    x = d.b.copy()
    x[:, 1, :] = 0.0
    t = exchange.Matches.build(replace(d, b=x))
    assert t.size == 40320
    cfg = exchange.settings()
    o = t.orders(cfg, np.random.default_rng(4))
    assert o.shape == (400, 8) and np.array_equal(o[0], np.arange(8))
    assert np.all(np.sort(o, axis=1) == np.arange(8))
    assert np.array_equal(o, t.orders(cfg, np.random.default_rng(4)))


def test_whole_orbit_error_bound_including_serial_dependence():
    """Count every permissible assignment for an arbitrary fixed serial trace."""
    d = simulate.design("matched")
    cfg = exchange.settings()
    m = bank.Bank.prepare(d, "broad")
    t = exchange.OrderTest.prepare(m, cfg)
    rng = np.random.default_rng(9)
    order = t.groups.orders(cfg, rng)
    b = rng.normal(size=(8, 16)).cumsum(axis=1)
    p, w = m.issue(rng.normal(size=128))
    # Check full exchangeability under N. Under C retain nonexchangeable direct effects.
    z = t.contrasts(b.ravel(), order, lag=True)
    direct = d.b[:, 0, 1:] * 20
    for source in (b, b + direct):
        assert np.array_equal(z, t.contrasts(source.ravel(), order, lag=True))
        all_rows = t.contrasts(source.ravel(), order, lag=False)
        c, h, hist = t.numerator
        a, baseline, _ = exchange.allocate(
            w[1] + c.score(p[1], all_rows, False),
            w[2] + h.score(p[2], all_rows, False),
            hist.score(p[2], z, False),
            14,
        )
        for x in [a, baseline]:
            assert np.count_nonzero(x) <= 14 and np.count_nonzero(x == 2) <= 14
