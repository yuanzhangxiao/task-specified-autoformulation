"""Cross-arm leakage, future observations and silent fallbacks must fail replay."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths import issue, trials
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_selection import policy, release, selection
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_hypothesis_selection_policy import candidate


def example():
    pool = {}
    rosters = {}
    for i, a in enumerate(selection.ARMS):
        roster = [a + str(k) for k in range(20)]
        for j, key in enumerate(roster):
            numbers = ("consistent",) if j > 0 and i else ("bypass",)
            pool[key] = candidate(key, 0.1 + i * 0.01 + j * 0.02, *numbers)
        rosters[a] = roster
    results = {
        k: {"loss": row.loss, "cost": row.cost, "issues": []} for k, row in pool.items()
    }
    info = {
        "selected": trials.decision(results, rosters, None),
        "parent_loss": None,
        "rosters": rosters,
    }
    return pool, info


def test_selected_mechanisms_are_local_to_a_roster():
    pool, info = example()
    best = selection.compare(info, pool, False)
    assert best["selected"]["protected"]["F"]["all_vetoed"]
    assert best["selected"]["protected"]["D"]["key"] == "D1"
    assert best["selected"]["protected"]["H"]["key"] == "H1"
    assert best["selected"]["protected"]["H"]["common_checks_complete"]
    assert not selection.compare(info, pool, True)["selected"]["protected"]["H"][
        "common_checks_complete"
    ]
    assert best["selected"]["near"]["H"]["key"] == "H0"
    assert not best["portfolios"]["F"]["supported"]
    info["rosters"]["H"][0] = "D0"
    with pytest.raises(ValueError, match="opportunities"):
        selection.compare(info, pool, False)


def test_distinct_fit_reused_with_no_new_measurements(monkeypatch):
    pool, info = example()
    decision = selection.compare(info, pool, False)["selected"]
    schedules = [inputs(oscillator()[0][0])]
    y0 = schedules[0]["initial"]["position"]
    response = {"position": [y0] * len(schedules[0]["time"])}
    parent = [
        {
            "design": ids.content_hash(schedules[0]),
            "method": "start",
            "model": "parent",
            "scientific_eligible": False,
            "fallback": True,
            "predicted": response,
        }
    ]
    calls = []

    def simulate(_, __, trial, q):
        assert set(q) == set(schedules[0]) and "targets" not in q
        calls.append(trial[ids.DIGEST])
        if trial[ids.DIGEST] == "D1":
            return None, {"issues": ["unstable"]}
        return response, {"issues": []}

    records = {
        key: {ids.DIGEST: key, "option": {"label": "graph", "origin": "algorithm"}}
        for key in pool
    }
    monkeypatch.setattr(issue, "simulate", simulate)
    info["settings"] = {}

    def run():
        return release.predict(brief(), info, records, decision, schedules, parent)

    events = run()
    assert len(calls) == len(set(calls)) == 5
    preds = events[0]["arms"]
    assert len(preds) == 12
    assert preds["protected/D"]["fallback"]
    assert preds["protected/D"]["origin"] == "return_to_parent"
    ref = [
        {
            "design": parent[0]["design"],
            "arms": {a: preds["original/" + a] for a in selection.ARMS},
        }
    ]
    release.validate(brief(), schedules, ref, events, decision)
    changed = deepcopy(events)
    changed[0]["arms"].pop("protected/F")
    with pytest.raises(ValueError, match="missing"):
        release.validate(brief(), schedules, ref, changed, decision)
    selected = decision["protected"]["H"]
    selected["key"] = "D1"
    with pytest.raises(ValueError, match="outside"):
        run()
    selected["key"] = "H1"
    schedules[0]["targets"] = {}
    with pytest.raises(ValueError, match="exactly"):
        run()


def test_full_tier_priority_exhaustively_on_small_invented_rosters():
    import itertools

    for labels in itertools.product(
        ("bypass", "unresolved", "conflict", "consistent"), repeat=4
    ):
        pool = [candidate(str(j), j / 2 + 0.01, v) for j, v in enumerate(labels)]
        result = policy.choose(pool, "protected")
        if set(labels) == {"bypass"}:
            assert result["all_vetoed"] and result["key"] == "0"
            continue
        desired = next(
            v for v in ("consistent", "unresolved", "conflict") if v in labels
        )
        assert result["key"] == str(labels.index(desired))
