"""Finite-roster certificates, budget bounds, immutable training-event scores."""

from math import fsum, nan
from random import Random

import pytest

from autoformalism.research.finite_revision_search import select_revision


def score(loss, shape, peak=None):
    return {"features": {"shape": shape, "peak": peak}, "nmse": loss}


def rank(record):
    return (
        record["feature_failures"],
        record["nmse_sum"],
        not record["is_parent"],
        record["candidate"],
    )


def oracle(roster, parent):
    feasible = []
    for name, panel in roster.items():
        if any("error" in r for r in panel.values()):
            continue
        if any(
            was is True and panel[e]["features"][feature] is not True
            for e, original in roster[parent].items()
            for feature, was in original["features"].items()
        ):
            continue
        failures = sum(
            v is False for row in panel.values() for v in row["features"].values()
        )
        feasible.append(
            (failures, fsum(r["nmse"] for r in panel.values()), name != parent, name)
        )
    return min(feasible)


@pytest.mark.parametrize("seed", range(20))
def test_exhaustive_and_pruned_equal_independent_oracle_with_budget_brackets(seed):
    rng = Random(seed)
    events = [f"train_{i}" for i in range(4)]
    names = [f"child_{i}" for i in range(5)]
    roster = {
        name: {
            e: score(
                rng.choice([0, 0.125, 4, 1e16]),
                rng.random() > 0.7,
                None if i % 2 else rng.random() > 0.5,
            )
            for i, e in enumerate(events)
        }
        for name in ["parent", *names]
    }
    roster["child_1"]["train_1"] = {"error": "solver failed"}
    rng.shuffle(names)
    optimum = oracle(roster, "parent")

    def simulate(exhaustive=False, budget=None):
        calls = []

        def run(name, event):
            calls.append((name, event))
            return roster[name][event]

        record = select_revision(
            "parent",
            roster["parent"],
            names,
            run,
            max_evaluations=budget,
            exhaustive=exhaustive,
        )
        assert record["evaluations"] == len(set(calls)) == len(calls)
        assert record["exhaustive_evaluations"] == 20
        assert sum(record["counts"].values()) == len(names)
        return record

    for exhaustive in (False, True):
        result = simulate(exhaustive)
        assert result["certified"] and rank(result["incumbent"]) == optimum
        assert rank(result["lower_bound"]) == optimum
        if exhaustive:
            assert result["evaluations"] == result["exhaustive_evaluations"]

    for budget in (0, 1, 6, 12, 19, 20):
        partial = simulate(budget=budget)
        assert partial["evaluations"] <= budget
        assert rank(partial["lower_bound"]) <= optimum <= rank(partial["incumbent"])
        if partial["certified"]:
            assert partial["selected"] == optimum[-1]


def test_feasible_incumbents_ties_and_budget_boundary():
    parent = {"train_b": score(0, False), "train_a": score(0, True)}
    calls = []

    def fixed(name, event):
        calls.append((name, event))
        return score(0, True)

    limited = select_revision("p", parent, ["z", "a", "q"], fixed, max_evaluations=2)
    assert calls == [("z", "train_a"), ("z", "train_b")]
    assert limited["selected"] == "z" and not limited["certified"]
    assert limited["lower_bound"]["candidate"] == "a"
    assert limited["candidates"]["a"]["status"] == "pending"
    assert limited["candidates"]["q"]["status"] == "pending"  # a possible tie winner

    calls.clear()
    completed = select_revision("p", parent, ["z", "a", "q"], fixed)
    assert completed["selected"] == "a" and completed["certified"]
    assert completed["evaluations"] == 4
    assert completed["candidates"]["q"]["status"] == "pruned"

    perfect = {"train_a": score(0, True)}
    result = select_revision("z", perfect, ["a"], fixed, max_evaluations=0)
    assert result["selected"] == "z" and result["certified"]
    assert result["evaluations"] == 0 and result["counts"]["pruned"] == 1
    empty = select_revision("z", perfect, [], fixed)
    assert empty["selected"] == "z" and empty["certified"]


def test_protected_failure_forecast_failure_and_monotone_bound():
    p = {"train_1": score(1, True), "train_2": score(1, False)}
    rows = {
        "invalid_fit": [score(0, True), {"error": "nonfinite"}],
        "regresses": [score(0, False), score(0, True)],
        "expensive": [score(1e9, True), score(0, True)],
        "best": [score(0, True), score(2, True)],
        "cannot_beat": [score(3, True), score(0, True)],
    }

    def available(name, event):
        return rows[name][int(event[-1]) - 1]

    res = select_revision("p", p, list(rows), available)
    # One fewer failure wins regardless of its much larger summed NMSE.
    assert res["candidates"]["expensive"]["status"] == "eligible"
    assert res["selected"] == "best"
    assert res["candidates"]["regresses"]["witness"] == {
        "event": "train_1",
        "features": ["shape"],
    }
    assert res["candidates"]["invalid_fit"]["reason"] == "forecast_error"
    assert res["candidates"]["cannot_beat"]["evaluations"] == 1
    assert res["candidates"]["cannot_beat"]["reason"] == "cannot_improve_incumbent"


@pytest.mark.parametrize(
    "bad",
    [
        score(-0.1, True),
        score(nan, True),
        score(True, True),
        score(0, "pass"),
        score(0, None),
        score(0, True, True),
        {"nmse": 2},
        {"features": {}, "nmse": 1},
        {"error": 1},
        {"error": "fail", "nmse": 0},
        None,
    ],
)
def test_malformed_challenger_or_changed_applicability_raises(bad):
    parent = {"train_0": score(1, False)}
    with pytest.raises(ValueError):
        select_revision("p", parent, ["candidate"], lambda n, e: bad)


@pytest.mark.parametrize("event", ["val_001", "test_000", "train_"])
def test_no_official_assessment_events(event):
    with pytest.raises(ValueError, match=r"train_"):
        select_revision("p", {event: score(1, False)}, ["x"], lambda n, e: None)


def test_invalid_roster_budget_or_parent():
    p = {"train_a": score(1, False)}
    for names in (["p"], [""], ["x", "x"], "x"):
        with pytest.raises(ValueError):
            select_revision("p", p, names, lambda n, e: None)
    for budget in (False, 1.1, -1):
        with pytest.raises(ValueError):
            select_revision("p", p, ["x"], lambda n, e: None, max_evaluations=budget)
    with pytest.raises(ValueError, match="full event budget"):
        select_revision(
            "p", p, ["x"], lambda n, e: None, exhaustive=True, max_evaluations=0
        )
    for parent in (
        {},
        {"train_a": {"error": "missing"}},
        {"train_a": score(nan, True)},
    ):
        with pytest.raises(ValueError):
            select_revision("p", parent, [], lambda n, e: None)


def test_interrupted_evaluator_propagates_and_replays_from_cache():
    parent = {"train_1": score(2, False), "train_2": score(2, False)}
    cache = {}

    def interrupted(name, event):
        if event == "train_2":
            raise TimeoutError("worker disconnected")
        cache[name, event] = score(0.5, True)
        return cache[name, event]

    with pytest.raises(TimeoutError):
        select_revision("parent", parent, ["c"], interrupted)

    fresh_calls = []

    def resume(name, event):
        if (name, event) not in cache:
            fresh_calls.append(event)
            cache[name, event] = score(0.5, True)
        return cache[name, event]

    result = select_revision("parent", parent, ["c"], resume)
    assert fresh_calls == ["train_2"]
    assert result["selected"] == "c" and result["certified"]


def test_round_loss_sums_once_and_tie_by_id():
    # Incrementing a float by 1 twice would discard both additions at this scale.
    events = [f"train_{i}" for i in range(3)]
    reference = {e: score(0, False) for e in events}
    values = {"a": [1e16, 1, 1], "b": [1e16, 0, 0]}

    def evaluate(name, event):
        return score(values[name][int(event[-1])], True)

    for reverse in (False, True):
        names = sorted(values, reverse=reverse)
        result = select_revision("parent", reference, names, evaluate)
        assert result["selected"] == "b"
        assert result["incumbent"]["nmse_sum"] == 1e16


def test_inapplicable_features_contribute_nothing_for_either_model():
    p = {"train_1": score(3, None), "train_2": score(4, None)}
    result = select_revision("p", p, ["c"], lambda n, e: score(2, None))
    assert (result["selected"], result["incumbent"]["feature_failures"]) == ("c", 0)
