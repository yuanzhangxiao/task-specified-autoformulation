"""Check prefix compression and the equality for every funding order on toy lists."""

import itertools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.fit_allocation import lattice as l
from scripts.fit_allocation import market as a
from scripts.fit_allocation import profiles as p
from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid.modes import Term
from scripts.transfer_hybrid.records import Sample, Training


def toy(x, y):
    null = fit.Hypothesis((), (0.0,), (), 1.0, 1.0, 0)

    def offer(i):
        return a.Offer(((), Term("x" + str(i + 1), "direct")), float(i))

    def buy(key):
        return a.Paid(replace(null, selection=1 / (1 + int(key[1].driver[1:]))), 1, 0)

    return SimpleNamespace(
        null=null, buy=buy, tracks=[list(map(offer, t)) for t in (x, y)]
    )


@pytest.mark.parametrize(
    "x,y",
    [
        ([0, 1, 2], [3, 4]),
        ([1, 2, 3, 4], [4, 3, 2, 1]),
        ([0, 0, 1, 3], [3, 0, 2, 2, 0]),
        ([0, 1], [0, 1]),
        ([], [2, 1, 1, 0]),
        ([0, 1, 2, 3, 4, 5], [0, 3, 4, 5, 6, 7]),
    ],
)
def test_hindsight_reachability(x, y):
    lattice = l.Lattice(toy(x, y))
    full = {0}
    for b in range(9):
        assert full == {lattice.advance(0, k, b) for k in range(b + 1)}
        full = {lattice.step(m, j) for m in full for j in (0, 1)}
    v = lattice.world()
    assert min(v.splits) == min(v.reserve)


def test_all_blocks_match_causal_walk():
    rng = np.random.default_rng(618)
    x = rng.normal(size=(5, 38, 2))
    t = Training(
        Sample(x, np.roll(x[:, :, 1], 2, axis=1)),
        np.zeros(5, dtype=int),
        "training",
        1.0,
    )
    h = fit.Proposal(
        [{"driver": "x1", "mode": "adapt", "sign": "open", "doubling": "open"}], {}
    )
    eng = fit.Engine(t)
    tape = p.Archive(t, eng.search(), eng.search(h))
    graph = l.Lattice(tape)
    out = graph.world()
    for k in range(25):
        path = a.execute(tape, {"split": k})
        assert path.best == out.splits[k]
    for seq in itertools.product((0, 3, 6), repeat=l.ROUNDS):
        s = a.Market(tape)
        word = 0
        for depth, k in enumerate(seq):
            if depth:
                assert out.signals[depth][word] == s.question().bits()
            s.previous = s.best
            for i in range(a.WIDTH):
                assert s.step(int(i >= k))
            word = l.ACTIONS * word + k
        assert s.best == out.reserve[word]
