"""Empirical optimization sees only previous observations, with whole-system votes."""

import numpy as np
import pytest

from scripts.fit_allocation import lattice as t
from scripts.fit_allocation import market as m
from scripts.fit_allocation import planning as p


def world(best_d, advise):
    path = np.arange(t.ACTIONS**t.ROUNDS)
    regret = (path % t.ACTIONS != best_d).astype(float)
    bits = [np.zeros(t.ACTIONS**i, dtype=np.uint8) for i in range(t.ROUNDS)]
    bits[-1].fill(advise)
    return t.World(
        tuple(bits), regret, regret[[t.block_address(t.blocks(k)) for k in range(25)]]
    )


def test_tree_can_learn_feedback_only_if_signal_available():
    worlds = [world(6, 0), world(0, 1)]
    result = p.fit(worlds, ["a", "b"])
    assert result["fixed"]["utility"] == 0.75
    assert result["learned"]["utility"] == result["ceiling"] == 1.0
    assert result["guarded"]["questions"] == 1
    assert result["learned"]["policy"]["next"]["next"]["next"]["ask"] == m.QUESTIONS[0]
    blocked = p.fit(worlds, ["a", "b"], questions=())
    assert blocked["learned"]["utility"] == blocked["schedule_utility"] == 0.75
    for w in worlds:
        addr = p.address(w, result["learned"]["policy"])
        assert w.reserve[addr] == 0


def test_duplicate_outputs_and_seeds_share_one_vote_and_ties_are_stable():
    tasks = [world(0, 0)] * 6 + [world(6, 0), world(6, 0)]
    v = p.fit(tasks, ["big"] * 6 + ["b", "c"])
    assert v["systems"] == 3
    assert v["fixed"]["policy"] == {"split": 24}
    assert v["fixed"]["utility"] == pytest.approx(5 / 6)
    assert v["learned"]["questions"] == 0
    assert p.fit(list(reversed(tasks)), ["b", "c"] + ["big"] * 6) == v
    with pytest.raises(ValueError, match="previously"):
        p.fit([], [])
    with pytest.raises(ValueError, match="previously"):
        p.fit(tasks, ["a"])
    bad = world(0, 0)
    bad.reserve[0] = np.nan
    with pytest.raises(ValueError, match="historical"):
        p.fit([bad], ["single"])
