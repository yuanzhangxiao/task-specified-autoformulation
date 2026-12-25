"""Compare online allocation with the original solver and verify information flow."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from scripts.fit_allocation import market as a
from scripts.fit_allocation import profiles as p
from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid.records import Sample, Training


def example(seed=875):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(8, 64, 2))
    y = (
        0.55 * u[:, :, 0]
        + np.roll(u[:, :, 1], 2, axis=1)
        + rng.normal(scale=0.1, size=u.shape[:2])
    )
    data = Training(Sample(u, y), np.zeros(len(u), dtype=int), "Anonymous", 1.0)
    facts = [
        {"driver": "x2", "mode": "cascade", "sign": "open", "doubling": "open"},
        {"driver": "x1", "mode": "adapt", "sign": "open", "doubling": "open"},
    ]
    return data, fit.Proposal(facts, {"h1": ["abs(X)"]})


def tree(k):
    nodes = {}
    for start in reversed(range(0, a.BUDGET, a.WIDTH)):
        nodes = {"d": min(a.WIDTH, max(0, k - start)), "next": nodes}
    return nodes


def test_unchanged_engines_and_lazy_execution():
    data, h = example()
    e = fit.Engine(data)
    live = p.Live(e, h)
    market = a.Market(live)
    assert market.fronts()[0] == market.fronts()[1]
    assert e.solved == {}
    assert market.step(a.D) and len(e.solved) == 1
    market.fronts()
    assert market.cursors[a.H].position == 1
    assert len(e.solved) == 1
    result = a.execute(live, {"split": 18})
    assert len(e.solved) == len(result.log) == 24
    assert len(result.paid) == 24
    assert [r.side for r in result.log] == [a.D] * 18 + [a.H] * 6
    assert result.log == a.execute(live, tree(18)).log
    baseline = fit.Engine(data)
    d, g = baseline.search(), baseline.search(h)
    tape = p.Archive(data, d, g)
    for split, log in [(24, d), (0, g)]:
        s = a.execute(live, {"split": split})
        assert log["arms_cost"]["calls"] == s.calls
        assert [x["candidate"] for x in log["fits"]] == [
            v.hypothesis.record() if v.hypothesis else None for v in s.log
        ]
    for plan in ({"local": True}, {"race": True}, {"split": 8}, tree(18), tree(0)):
        assert a.execute(live, plan).log == a.execute(tape, plan).log
    assert result.log[:18] == a.execute(live, tree(24)).log[:18]
    small = a.execute(live, tree(18), limit=3)
    assert small.calls == 3 and len(small.log) <= 3
    assert small.log[-1].paid.calls <= 3
    assert a.execute(live, tree(18), limit=result.calls).log == result.log
    with pytest.raises(ValueError, match="Insufficient"):
        a.execute(live, tree(18), limit=result.calls + 1)
    with pytest.raises(ValueError, match="Trial matching"):
        a.execute(p.Live(fit.Engine(data), h), tree(18), limit=2)
    with pytest.raises(ValueError, match="prefix"):
        a.execute(tape, tree(18), limit=2)
    broken = copy.deepcopy(g)
    broken["fits"][0]["candidate"]["selection"] += 100
    with pytest.raises(ValueError, match="Shared"):
        p.Archive(data, d, broken)
    with pytest.raises(ValueError, match="observation"):
        a.execute(live, {"ask": "stalled"})
    with pytest.raises(ValueError, match="split"):
        a.execute(live, {"split": 25})


def test_no_future_information_revealed():
    data, h = example()
    engine = fit.Engine(data)
    live = p.Live(engine, h)
    core = a.Market(live)
    for _ in range(6):
        assert core.step(a.D)
    assert len(engine.solved) == 6
    assert isinstance(core.question(), a.Signals)
    assert len(engine.solved) == 6
    assert core.question().bits() in range(2 ** len(a.QUESTIONS))
    x = core.log[0].offer
    assert not a.guided_better(x, x)
    assert a.guided_better(None, x)
    assert not a.guided_better(x, None)
    with pytest.raises(ValueError, match="loss"):
        replace(x, estimated_sse=float("nan"))
    with pytest.raises(ValueError, match="charge"):
        replace(core.log[0].paid, calls=0)
    with pytest.raises(ValueError, match="allocation"):
        core.step(-1)


def test_no_duplicate_charges_if_offers_identical():
    data, _ = example()
    solver = p.Live(fit.Engine(data), fit.EMPTY)
    base = a.execute(solver, {"split": 24})
    for k in (0, 5, 13, 18, 21):
        row = a.execute(solver, tree(k))
        assert row.paid == base.paid
        assert row.best == base.best and row.calls == base.calls
        assert row.options == base.options
