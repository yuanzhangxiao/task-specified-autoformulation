"""Start recovery preserves trial accounting, independence and replay checks."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import candidate_fitting as candidate
from autoformalism.research import feasible_starts
from tests.test_candidate_fitting import _case


def _problem(monkeypatch, reject):
    """Use real searches and replays with a controlled invalid arithmetic region."""
    c, s, train = _case()
    e = candidate._Engine(c, s, train, candidate.analyze_support(c, s, train), 100)
    weight = candidate.weights(e.rows, e.names, [], [])
    evaluate = e.model.run
    calls = []

    def run(records, x):
        calls.append(x.copy())
        if reject(x[e.keys.index("a")]):
            raise ArithmeticError("invalid flow")
        return evaluate(records, x)

    monkeypatch.setattr(e.model, "run", run)
    return e, weight, calls


def _seed(e, value):
    x = e.start.copy()
    x[e.keys.index("a")] = value
    return x


def test_ordinary_case_preserves_original_result_and_calls(monkeypatch):
    e, w, calls = _problem(monkeypatch, lambda _: False)
    x = e.starts[0]
    expected = e.search(x, w, 60)
    calls.clear()
    assert feasible_starts.search(e, x, w, 60, index=0) == expected
    assert len(calls) == expected["calls"]


def test_penalty_gradient_never_certifies_convergence_and_probes_are_billed(
    monkeypatch,
):
    e, w, calls = _problem(monkeypatch, lambda a: a < 0)
    x = _seed(e, -0.6)
    e.starts = (e.start, x)
    old = deepcopy(e.starts)
    result = feasible_starts.search(e, x, w, 60, index=1)
    ledger = result["start_recovery"]
    assert ledger["restored"] and ledger["replacement"]["a"] == pytest.approx(0.075)
    assert ledger["probe_calls"] == 2
    assert [p["admissible"] for p in ledger["probes"]] == [False, True]
    assert ledger["original"]["failures"] == ledger["original"]["calls"] > 0
    assert result["calls"] == len(calls) <= 60
    assert result["calls"] == sum(
        [ledger["original"]["calls"], ledger["probe_calls"], ledger["restart"]["calls"]]
    )
    assert result["failures"] == ledger["original"]["failures"] + 1
    assert all(np.array_equal(v[~e.free], e.start[~e.free]) for v in calls)
    assert result["terminal_matches"] and e.replay(result) is not None
    assert result["training_nmse"] < 1e-12
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    np.testing.assert_array_equal(e.starts, old)


def test_all_invalid_and_coincident_anchors_never_qualify(monkeypatch):
    e, w, calls = _problem(monkeypatch, lambda _: True)
    for x, y in ((e.start, e.start), (e.start, _seed(e, -0.4))):
        calls.clear()
        e.starts = (x, y)
        result = feasible_starts.search(e, y, w, 60, index=1, anchor=x)
        assert result["stop"] == "no_feasible_start"
        assert result["calls"] == result["failures"] == len(calls) <= 60
        assert not result["terminal_matches"]
        assert result["parameters"] is None
        ledger = result["start_recovery"]
        assert ledger["replacement"] is None and not ledger["restored"]
        assert ledger["probe_calls"] == (0 if x is y else 4)


def test_short_budget_reserves_jacobian_and_rejects_early_checkpoint(monkeypatch):
    e, w, calls = _problem(monkeypatch, lambda a: a < 0)
    x = _seed(e, -0.1)
    e.starts = (e.start, x)
    size = 1 + int(e.free.sum())
    short = feasible_starts.search(e, x, w, 2 * size, index=1)
    assert short["start_recovery"]["probe_calls"] == 0
    assert len(calls) == short["calls"] == size
    calls.clear()
    limit = 2 * size + 1
    result = feasible_starts.search(e, x, w, limit, index=1)
    assert result["calls"] == len(calls) == limit
    assert result["start_recovery"]["restored"]
    assert result["stop"] == "budget"
    assert not result["terminal_matches"]


def test_reserve_activates_only_when_no_sampled_checkpoint(monkeypatch):
    e, w, calls = _problem(monkeypatch, lambda _: False)
    x = _seed(e, -5.0)
    e.starts = (e.start, x)
    short = feasible_starts.search(e, x, w, 1, index=1)
    assert short["parameters"] is None
    assert short["failures"] == 0 and short["stop"] == "budget"
    calls.clear()
    good = feasible_starts.search(e, e.start, w, 1, index=0, reserve=60)
    assert "start_recovery" not in good and good["calls"] == len(calls) == 1
    calls.clear()
    result = feasible_starts.search(e, x, w, 1, index=1, reserve=60)
    assert 1 < result["calls"] == len(calls) <= 61
    assert result["start_recovery"]["restored"]
    assert result["start_recovery"]["original"]["stop"] == "budget"
    assert result["terminal_matches"] and e.replay(result) is not None
    with pytest.raises(ValueError, match="reserve"):
        feasible_starts.search(e, x, w, 1, index=1, reserve=-1)


def test_verified_anchor_and_sibling_replacement_are_never_copied(monkeypatch):
    e, w, _ = _problem(monkeypatch, lambda a: a < 0.35)
    e.starts = (_seed(e, -0.1), _seed(e, -0.3))
    anchor = _seed(e, 1.0)
    # The two original and declared seeds are invalid. Exclude a duplicate
    # sibling replacement that would otherwise be the first valid trial.
    sibling = _seed(e, 0.45)
    result = feasible_starts.search(
        e, e.starts[0], w, 60, index=0, anchor=anchor, avoid=sibling
    )
    ledger = result["start_recovery"]
    assert ledger["restored"] and ledger["probes"][-1]["toward"] == "verified"
    new = e.vector(ledger["replacement"])
    for prior in [*e.starts, e.start, anchor, sibling]:
        assert feasible_starts._distinct(e, new, prior)


def test_changed_fixed_or_unregistered_start_is_rejected(monkeypatch):
    e, w, calls = _problem(monkeypatch, lambda _: True)
    bad = e.start.copy()
    bad[~e.free] += 1
    with pytest.raises(ValueError, match="fixed"):
        feasible_starts.search(e, bad, w, 60, index=0)
    with pytest.raises(ValueError, match="registered"):
        feasible_starts.search(e, e.start, w, 60, index=2)
    assert not calls
    with pytest.raises(ValueError, match="coordinates"):
        feasible_starts.search(e, e.start, w, 60, index=0, anchor={"unknown": 1.0})
