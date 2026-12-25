"""All methods see the same data, budgets and refit rule."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.fit_allocation import contest as c
from scripts.transfer_hybrid import fit, train
from scripts.transfer_hybrid.records import Sample, Training


def scenario():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(8, 64, 2))
    y = np.roll(x[:, :, 0], 2, axis=1) + 0.05 * np.abs(x[:, :, 1]) + 0.2 * x[:, :, 0]
    data = Training(Sample(x, y), np.zeros(8, dtype=int), "blind", 1.0)
    facts = [{"driver": "x2", "mode": "lag", "sign": "open", "doubling": "open"}]
    ideas = {
        k: fit.EMPTY
        if k == "D"
        else fit.Proposal(facts, {"h1": ["abs(X)"]} if k.startswith("LF") else {})
        for k in train.POLICIES
    }
    engine = fit.Engine(data)
    ref = {k: engine.search(v) for k, v in ideas.items()}
    pilot = {
        "d": 6,
        "next": {
            "d": 6,
            "next": {
                "d": 6,
                "next": {"ask": "guided_leads", "yes": {"d": 3}, "no": {"d": 5}},
            },
        },
    }
    plans = {
        v: {
            "learned": {"policy": pilot},
            "guarded": {"policy": pilot},
            "fixed": {"policy": {"split": 7}},
        }
        for v in c.ARMS
    }
    return data, ideas, ref, plans


def test_checked_live_replay_and_no_metadata():
    data, ideas, ref, plans = scenario()
    x = c.compare(data, ideas, ref, plans)
    assert set(x["complete"]) == set(c.names(c.ALL))
    assert set(x["prefix"]) == set(c.names(c.METHODS))
    assert {v["trials"] for v in x["prefix"].values()} == {x["trial_cap"]}
    assert min(v["slots"] for v in x["complete"].values()) == 24
    p = x["complete"]["LF617_s18"]
    assert p["guided"] == 6 and p["has_core"]
    assert x == c.compare(
        replace(data, dt=13.0, description="unrelated"), ideas, ref, plans
    )
    from scripts.fit_allocation import handoff, stopping
    from scripts.fit_allocation import standalone as cold

    def always(k):
        leaf = {"stop": k}
        for _ in range(k):
            leaf = {"continue": leaf}
        return {"policy": leaf}

    choices = handoff.select(
        data, ideas, {"L": always(0), "LF": always(stopping.B)}, plans, x
    )
    assert choices["selected"]["LF829"]["source"] == "D"
    assert choices["selected"]["L617"]["source"] == "L617_s00"
    assert all(z["trials"] == choices["cap"] for z in choices["prefix"].values())

    zero = {"d": 0, "next": {"d": 0, "next": {"d": 0, "next": {"d": 0}}}}
    short = {a: {"learned": {"policy": zero}} for a in c.ARMS}
    # The short validation policy below is exercised via a fresh audited panel.
    for a in c.ARMS:
        short[a].update(fixed=plans[a]["fixed"], guarded=plans[a]["guarded"])
    switched = c.compare(data, ideas, ref, short)
    early = handoff.select(
        data, ideas, {"L": always(0), "LF": always(0)}, short, switched
    )
    assert early["prefix"]["D"]["trials"] == early["cap"]
    model = cold.select(data, ideas["LF617"], {"split": 18})
    cold.verify(x, "LF617_s18", model)
    model["receipt"]["trials"] += 1
    with pytest.raises(ValueError, match="diverged"):
        cold.verify(x, "LF617_s18", model)
    ref["D"]["fits"][0]["sponsor"] = 123
    with pytest.raises(ValueError, match="individual fit"):
        c.compare(data, ideas, ref, plans)
