"""Finite-model minima, all ties, and honest interruption of a cost tier."""

from fractions import Fraction
from random import Random

import pytest

from autoformalism.research.minimum_cost_repair import minimum_cost_repairs


def score(passed=True, loss=0.0, peak=None):
    return {"features": {"range": passed, "peak": peak}, "nmse": loss}


def panel():
    return {"train_a": score(), "train_b": score(False)}


def test_assess_all_co_minima_but_never_qualify_higher_costs():
    costs = {"large": 7, "second": 4, "failed_fit": 1, "first": 4, "no_edit": 0}
    callbacks = []

    def qualify(name):
        callbacks.append(("fit", name))
        return "fit_misses_fidelity" if name == "failed_fit" else None

    def forecast(name, event):
        callbacks.append((name, event))
        return score(name != "no_edit", loss=0.25)

    result = minimum_cost_repairs(costs, panel(), forecast, qualify=qualify)
    assert result["status"] == "minimum_found" and result["certified"]
    assert result["adequate"] == ["first", "second"]
    assert result["minimum_cost"] == 4 and result["minimum_cost_certified"]
    assert result["qualifications"] == 4 and result["evaluations"] == 5
    assert ("fit", "large") not in callbacks
    assert result["candidates"]["large"]["status"] == "higher_cost"
    assert result["candidates"]["no_edit"]["witness"] == {
        "event": "train_a",
        "failed_features": ["range"],
    }
    assert result["candidates"]["failed_fit"]["reason"] == "fit_misses_fidelity"


def test_budget_can_certify_cost_before_all_scientific_alternatives():
    costs = {"a": 0, "b": 0, "c": 0, "large": 5}
    result = minimum_cost_repairs(costs, panel(), lambda *_: score(), max_evaluations=3)
    assert result["status"] == "budget_limited" and not result["certified"]
    assert result["minimum_cost"] == result["unresolved_cost_lower_bound"] == 0
    assert result["minimum_cost_certified"]
    assert result["adequate"] == ["a"]
    assert result["counts"] == {"adequate": 1, "pending": 2, "higher_cost": 1}
    assert result["candidates"]["b"]["evaluations"] == 1
    assert result["qualifications"] == 2 and result["evaluations"] == 3


def test_zero_budget_abstention_known_absence_and_zero_edit():
    def uncalled(*_args):
        pytest.fail("no evaluation should be dispatched")

    costs = {"a": 0, "b": 1}
    result = minimum_cost_repairs(costs, panel(), uncalled, max_evaluations=0)
    assert result["status"] == "budget_limited"
    assert result["adequate"] == [] and not result["minimum_cost_certified"]
    assert result["minimum_cost"] is None and result["unresolved_cost_lower_bound"] == 0
    result = minimum_cost_repairs(
        costs, panel(), uncalled, qualify=lambda _: "excluded"
    )
    assert result["status"] == "no_adequate_repair" and result["certified"]
    assert result["qualifications"] == 2 and result["evaluations"] == 0
    empty = minimum_cost_repairs({}, panel(), uncalled)
    assert empty["status"] == "no_adequate_repair" and empty["certified"]
    passed = minimum_cost_repairs(costs, panel(), lambda *_: score(), max_evaluations=2)
    assert passed["certified"] and passed["adequate"] == ["a"]
    assert passed["unresolved_cost_lower_bound"] is None


def test_exact_partial_mean_bound_does_not_reject_threshold_equality():
    costs = {"a": 0, "b": 1, "c": 3}
    losses = {
        "a": [1.0000000000000002, 0],
        "b": [1.0, 0],
        "c": [0, 0],
    }

    def evaluate(name, event):
        return score(True, losses[name][event == "train_b"])

    result = minimum_cost_repairs(costs, panel(), evaluate, max_mean_nmse=0.5)
    assert result["evaluations"] == 3
    assert result["candidates"]["a"]["witness"]["mean_nmse_lower_bound"] > 0.5
    assert result["adequate"] == ["b"]
    assert result["candidates"]["b"]["mean_nmse"] == 0.5
    exhaustive = minimum_cost_repairs(
        costs, panel(), evaluate, max_mean_nmse=0.5, exhaustive=True
    )
    assert exhaustive["adequate"] == ["b"] and exhaustive["evaluations"] == 6
    assert exhaustive["candidates"]["c"]["status"] == "adequate"


@pytest.mark.parametrize("seed", range(12))
def test_against_independent_oracle_with_ties_and_budget(seed):
    rng = Random(seed)
    names = list("abcdef")
    events = ["train_a", "train_b", "train_c"]
    ref = {e: score(False, 0.0, None if i == 1 else True) for i, e in enumerate(events)}
    costs = {name: rng.randrange(3) for name in names}
    fits = {name: rng.choice([None, None, None, "fit_failed"]) for name in names}
    rows = {
        name: {
            e: score(
                rng.random() < 0.9,
                rng.choice([0.0, 0.25, 0.5, 1.0]),
                None if i == 1 else rng.random() < 0.9,
            )
            for i, e in enumerate(events)
        }
        for name in names
    }
    rows["a"][events[-1]] = {"error": "declared numerical failure"}
    feasible = []
    for name in names:
        if fits[name] or any(
            "error" in r or False in r["features"].values() for r in rows[name].values()
        ):
            continue
        losses = [Fraction(r["nmse"]) for r in rows[name].values()]
        if sum(losses) <= len(events) / 2:
            feasible.append(name)
    optimum = min((costs[n] for n in feasible), default=None)
    winners = sorted(n for n in feasible if costs[n] == optimum)

    def run(**kwargs):
        return minimum_cost_repairs(
            costs,
            ref,
            lambda n, e: rows[n][e],
            qualify=fits.get,
            max_mean_nmse=0.5,
            **kwargs,
        )

    for exhaustive in (False, True):
        result = run(exhaustive=exhaustive)
        assert result["minimum_cost"] == optimum and result["adequate"] == winners
        assert result["certified"] and result["minimum_cost_certified"] == bool(winners)
    for budget in (0, 1, 3, 5, 10, 18):
        result = run(max_evaluations=budget)
        assert result["evaluations"] <= budget
        assert set(result["adequate"]) <= set(winners)
        if result["minimum_cost_certified"]:
            assert result["minimum_cost"] == optimum
        if result["certified"]:
            assert result["adequate"] == winners
        elif winners and not result["adequate"]:
            assert result["unresolved_cost_lower_bound"] <= optimum


@pytest.mark.parametrize(
    "row",
    [
        score(None),
        score(peak=True),
        score(loss=-1),
        {"error": 5},
        {"error": "", "features": {}},
    ],
)
def test_invalid_score_is_a_contract_error(row):
    with pytest.raises(ValueError):
        minimum_cost_repairs({"x": 0}, panel(), lambda *_: row)


def test_validate_contract_and_propagate_interruptions():
    for costs in ({"": 1}, {"x": -1}, {"x": False}, {"x": 1.2}):
        with pytest.raises(ValueError, match="cost"):
            minimum_cost_repairs(costs, panel(), lambda *_: score())
    for ref in ({}, {"test_001": score()}, {"train_": score()}):
        with pytest.raises(ValueError, match=r"train_"):
            minimum_cost_repairs({}, ref, lambda *_: score())
    for kwargs in (
        {"max_mean_nmse": -1},
        {"max_mean_nmse": True},
        {"max_mean_nmse": float("nan")},
        {"max_evaluations": -1},
        {"max_evaluations": 0, "exhaustive": True},
        {"qualify": lambda _: False},
    ):
        with pytest.raises(ValueError):
            minimum_cost_repairs({"x": 1}, panel(), lambda *_: score(), **kwargs)
    cache = {}

    def interrupt(name, event):
        if event == "train_b":
            raise TimeoutError("interrupted worker")
        cache[name, event] = score()
        return cache[name, event]

    with pytest.raises(TimeoutError):
        minimum_cost_repairs({"x": 0}, panel(), interrupt)
    new = []

    def resume(name, event):
        if (name, event) not in cache:
            new.append((name, event))
            cache[name, event] = score()
        return cache[name, event]

    assert minimum_cost_repairs({"x": 0}, panel(), resume)["adequate"] == ["x"]
    assert new == [("x", "train_b")]
