"""Check equal accounting and the actual fitted alternatives on a generic ODE."""

import pytest

from scripts.graph_release import allocation as a
from tests.test_graph_release_flow_search import PROMPT, simulated


def test_equal_slots_and_overlap_accounting():
    pool = [{"rule": str(i), "equations": []} for i in range(26)]
    slots = a.allocate(pool[:12], pool[12:], list(reversed(range(14))))
    assert [len(v) for v in slots.values()] == [0, 4, 4, 4]
    assert slots["transfer"] == pool[-4:][::-1]
    slots = a.allocate(pool[:10], pool[12:], list(range(14)))
    assert [len(v) for v in slots.values()] == [0, 2, 2, 2]
    with pytest.raises(ValueError):
        a.allocate(pool[:9], pool[:1], [0])
    with pytest.raises(ValueError):
        a.allocate(pool[:9], pool[10:], [])


def test_actual_replay_reuses_fits_without_replacing_a_failed_decision(
    tmp_path, monkeypatch
):
    txt = PROMPT + " u must affect y. v must affect y."
    rows = simulated()
    r = a.fit(tmp_path, txt, rows)
    assert r["unique_fits"] <= 8 + 4 * 3
    trials = []
    for k in a.ARMS:
        m = a.read(tmp_path, r, k)
        trials.append(m["work"]["rollout_fits"])
        assert len(m["slots"]) == trials[-1]
        assert r["choices"][k]["route"] != "abstain"
    assert len(set(trials[1:])) == 1
    assert trials[0] <= trials[1]
    monkeypatch.setattr(a.flow, "_refine", lambda *x: pytest.fail("repeated fit"))
    assert a.fit(tmp_path, txt, rows) == r
    with pytest.raises(ValueError):
        a.read(tmp_path, r | {"public": "changed"}, "breadth")
