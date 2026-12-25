"""A single switch at any paid fit, with a matched trial cap."""

import numpy as np
import pytest

from scripts.fit_allocation import market, profiles
from scripts.fit_allocation import stopping as s
from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid.records import Sample, Training


def test_post_fit_adaptation_no_lookahead():
    def make(label, when, signal):
        seq = tuple(k == 4 and signal for k in range(s.B))
        return s.Example(seq, np.abs(np.arange(s.B + 1) - when), label)

    a, b = make("a", 5, True), make("b", 15, False)
    rule = s.learn([a, b])
    assert rule["utility"] == 1 and rule["tests"] == 1
    assert s.time(rule["policy"], b.progress) == 15
    assert s.time(rule["policy"], a.progress) == 5
    assert s.learn([make("a", 3, True), b])["utility"] < 1
    assert s.time(s.learn([a])["policy"], b.progress) == 5
    with pytest.raises(ValueError, match="depth"):
        s.time({"stop": s.B}, b.progress)


def test_deployed_switch_matches_fixed_prefix_and_truncation():
    x = np.random.default_rng(183).normal(size=(5, 43, 2))
    sample = Training(
        Sample(x, np.roll(x[:, :, 1], 2, axis=1)), np.zeros(5, dtype=int), "x", 1.0
    )
    e = fit.Engine(sample)
    proposal = fit.Proposal(
        [{"driver": "x1", "mode": "lag", "sign": "open", "doubling": "open"}], {}
    )
    engine = profiles.Live(e, proposal)
    bits = s.revealed(fit.Engine(sample).search())
    example = s.Example(bits, np.abs(np.arange(s.B + 1) - 15), "g")
    opposite = s.Example(tuple(not x for x in bits), np.arange(s.B + 1)[::-1], "h")
    plan = s.learn([example, opposite])["policy"]
    receipt, k = s.execute(engine, plan)
    assert k == 15 and len(e.solved) == 24
    assert receipt.log == market.execute(engine, {"split": 15}).log
    short, _ = s.execute(engine, plan, limit=27)
    assert short.log == market.execute(engine, {"split": 15}, limit=27).log
