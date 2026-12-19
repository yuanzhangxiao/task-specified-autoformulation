"""Progress is local to one objective, one integration grid and one start."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.research.fit_progress import Monitor


def _history(losses, unit=1.0, scale=1.0, shrinking=False):
    monitor = Monitor(np.array([unit]), 18, 31)
    for i, loss in enumerate(losses):
        point = np.array([unit * (0.8**i if shrinking else i / 10)])
        monitor.evaluated(point, loss * scale)
        # A much lower derivative probe is never an iterate.
        monitor.evaluated(point + 1e-8 * unit, 1e-16)
        if i:
            monitor.accepted(SimpleNamespace(x=point))
    return monitor


@pytest.mark.parametrize("scale,unit", [(1, 1), (1e-4, 1000), (100, 0.001)])
def test_accepted_gain_extends_same_solve(scale, unit):
    m = _history(np.linspace(1, 0.9, 9), unit, scale)
    assert m.allow()
    assert m.boundary == 26
    assert m.decisions[0]["reason"] == "productive"
    assert m.decisions[0]["loss"] == pytest.approx(0.9 * scale)
    assert m.decisions[0]["gain"] == pytest.approx(1 - 0.9 / 0.95)
    for i in range(8):
        m.evaluated(np.array([9.0 + i]), 0.001)
    assert not m.allow() and m.decisions[-1]["reason"] == "stale"


def test_plateau_after_two_windows_and_grace_only_once():
    m = _history(np.linspace(1, 0.999999, 9))
    assert not m.allow()
    assert m.decisions[-1]["reason"] == "stalled"
    m = _history(np.linspace(1, 0.999999, 9), shrinking=True)
    assert m.allow() and m.decisions[-1]["reason"] == "settling"
    for i in range(4):
        x = np.array([0.8 ** (9 + i)])
        m.evaluated(x, 0.999998 - i * 1e-8)
        m.evaluated(x + 1e-7, 0.1)
        m.accepted(SimpleNamespace(x=x))
    assert not m.allow()
    assert m.decisions[-1]["reason"] == "stalled"


def test_invalid_values_repeated_iterates_and_hard_stop():
    m = Monitor(np.ones(1), 4, 6)
    x = np.array([0.1])
    for loss in (float("nan"), None, 2.0, 2.0):
        m.evaluated(x, loss)
        m.accepted(SimpleNamespace(x=x))
    assert not m.allow() and m.accepted_count == 1
    assert m.decisions[0]["reason"] == "short_history"
    m = Monitor(np.ones(1), 1, 1)
    m.evaluated(x, None)
    assert not m.allow() and not m.decisions
    with pytest.raises(ValueError):
        Monitor(np.ones(1), 2, 1)


def test_in_place_extension_matches_uninterrupted_kernel():
    from autoformalism.research import candidate_fitting as fitter
    from tests.test_candidate_fitting import _case

    c, s, rows = _case()
    e = fitter._Engine(c, s, rows, fitter.analyze_support(c, s, rows), 100)
    w = fitter.weights(e.rows, e.names, [], [])
    regular = e.search(e.start, w, 90)
    observed = e.search(e.start, w, 90, soft_limit=90)
    info = observed.pop("progress")
    assert observed == regular
    assert info["accepted"] >= 4 and info["calls"] == regular["calls"]
    exact = e.search(e.start, w, 90, soft_limit=regular["calls"])
    assert not exact.pop("progress")["decisions"]
    assert exact == regular
    resumed = e.search(e.start, w, 90, soft_limit=regular["calls"] - 1)
    progress = resumed.pop("progress")
    assert progress["decisions"][0]["reason"] == "productive"
    assert resumed == regular


def test_restarts_only_stalled_replayed_lineages_and_leaves_fixed_values_alone():
    from autoformalism.research.fit_progress import retry_starts

    def last(i, reason):
        return {
            "start": i,
            "stage": "pooled",
            "report": {},
            "stop": "budget",
            "progress": {"decisions": [{"reason": reason}]},
        }

    source = {
        "attempts": [last(0, "stalled"), last(1, "productive")],
        "support": {"fixed": {"fixed": 2}},
        "seed": 100,
    }
    warm = [{"a": 1.0, "fixed": 2}, {"a": 1.03, "fixed": 2}]
    starts, changed = retry_starts(source, warm[0], warm)
    assert changed == [0] and starts[1] == warm[1]
    assert starts[0]["a"] != warm[0]["a"] == 1 and starts[0]["fixed"] == 2
    assert retry_starts(source, warm[0], warm) == (starts, changed)
    del source["attempts"][0]["report"]
    assert retry_starts(source, warm[0], warm) == (warm, [])


@pytest.mark.parametrize("earlier_valid", [False, True])
def test_extension_cannot_erase_verified_checkpoint_or_transfer_termination(
    monkeypatch, earlier_valid
):
    from autoformalism.research import candidate_fitting as fit
    from tests.test_candidate_fitting import _case

    c, s, rows = _case()
    e = fit._Engine(c, s, rows, fit.analyze_support(c, s, rows), 100)
    weights = fit.weights(e.rows, e.names, [], [])
    limited = e.search(e.start, weights, 15)
    extended = e.search(e.start, weights, 90, soft_limit=15)
    assert (
        extended["progress"]["soft_checkpoint"]["parameters"] == limited["parameters"]
    )
    assert extended["parameters"] != limited["parameters"]
    assert extended["terminal_matches"]
    calls = extended["calls"]
    replay = e.replay

    def check(point):
        if earlier_valid and point["parameters"] == limited["parameters"]:
            return replay(point)
        point["replay_reasons"] = ["resolution_unverified"]
        return None

    monkeypatch.setattr(e, "replay", check)
    assert fit._verified(e, extended) == earlier_valid
    assert extended["calls"] == calls
    if earlier_valid:
        assert extended["parameters"] == limited["parameters"]
        assert extended["stop"] == "earlier_checkpoint"
        assert not extended["terminal_matches"]
        assert extended["report"]["fit"]["parameters"] == limited["parameters"]
    else:
        assert "report" not in extended


def test_policy_bound_to_registered_cap_and_replays(tmp_path):
    from scripts.parent_breadth_checks import deep
    from tests.test_run_parent_breadth import _packet

    p = _packet()
    spec = p["pool"][0]["variants"][0]["spec"]
    fixed = deep(tmp_path / "fixed", p, spec, 400, "same")
    new = deep(tmp_path / "new", p, spec, 400, "same", progress=True)
    assert fixed["eligible"] and new["eligible"]
    assert new["calls"] == fixed["calls"] and new["nmse"] == fixed["nmse"]
    assert new["calls"] + sum(new["progress"]["unspent"]) == 400
    assert deep(tmp_path / "new", p, spec, 400, "same", progress=True) == new
    with pytest.raises(ValueError, match="identity"):
        deep(tmp_path / "new", p, spec, 400, "same")
    short = deep(tmp_path / "short", p, spec, 48, "same", progress=True)
    assert short["calls"] + sum(short["progress"]["unspent"]) == 48
    assert not short["eligible"]


def test_finish_protection_with_retry_slack_and_never_overdraw():
    from autoformalism.research import fit_progress
    from autoformalism.research import integrated_recovery as recovery
    from tests.test_candidate_fitting import _case

    c, s, rows = _case()
    rows[-1]["targets"]["y"] = [3, 4.5, 6.5, 8]
    with pytest.raises(ValueError, match="progress"):
        recovery.fitting.fit_candidate(
            c, s, rows, calls_per_start=40, progress_reserve=39
        )
    args = c, s, rows
    result = recovery.fitting.fit_candidate(
        *args, calls_per_start=45, guarded=True, progress_reserve=14
    )
    receipt = recovery.retry(*args, result)
    assert result["protected_needed"] and result["progress_budget"]["pooled_agreement"]
    assert result["numerical_agreement"]
    audit = fit_progress.account(result, receipt, 31, 14)
    assert audit["borrowed"] > 0
    assert sum(audit["unspent"]) + result["search_calls"] == 90
    with pytest.raises(ValueError, match="accounting"):
        fit_progress.account(result, receipt, 32, 14)


@pytest.mark.parametrize("replacement", [True, False])
def test_one_decision_per_solve_even_when_rescue_fails(replacement):
    from autoformalism.research.fit_progress import account

    first = {"decisions": [{"reason": "no_feasible_iterate"}]}
    final = {"decisions": [{"reason": "productive"}]}
    shot = {
        "start": 0,
        "calls": 15,
        "start_recovery": {
            "original_progress": first,
            "restart": {"calls": 7} if replacement else None,
        },
        "progress": final if replacement else first,
    }
    fit = {
        "attempts": [shot],
        "starts": [{}],
        "calls_per_start": 24,
        "search_calls": 15,
    }
    result = account(fit, {"status": "skipped", "search_calls": 0}, 18, 6)
    expected = ["no_feasible_iterate"]
    if replacement:
        expected.append("productive")
    assert result["decisions"] == expected
    assert result["unspent"] == [9]


@pytest.mark.parametrize("reserve", [0, 1, 5])
def test_initial_fit_cannot_register_unusable_retry(reserve):
    from autoformalism.research.candidate_fitting import fit_candidate
    from tests.test_candidate_fitting import _case

    with pytest.raises(ValueError, match="progress"):
        fit_candidate(*_case(), calls_per_start=30, progress_reserve=reserve)


@pytest.mark.parametrize("slope,restarted", [(10, []), (300, [0, 1])])
def test_real_solver_distinguishes_plateau_from_budget_stop(slope, restarted):
    """Two slopes form a curved valley. A third has no active input at all."""
    from autoformalism.research import (
        candidate_fitting,
        fit_progress,
        integrated_recovery,
    )
    from tests.test_candidate_fitting import _case

    c, s, rows = _case()
    c["required_inputs"] = []
    for i, row in enumerate(rows):
        row["targets"]["y"] = [20000 + t * slope * (i == 2) for t in range(4)]
        row["inputs"]["d"] = [int(i == 0)] * 4
        row["inputs"]["u"] = [int(i == 1)] * 4
    s["formula"]["parameters"].update(a=-1.2, b=1.0)
    s["formula"]["equations"]["y"] = "(1-a)*d+100*u*(b-a*a)+c*v"
    fit = candidate_fitting.fit_candidate(
        c, s, rows, calls_per_start=64, progress_reserve=16, guarded=True, seed=100
    )
    trial = integrated_recovery.retry(c, s, rows, fit)
    assert trial["status"] == "declined"
    ledger = fit_progress.account(fit, trial, 48, 16)
    assert ledger["restarted"] == restarted
    assert ("stalled" in ledger["decisions"]) == bool(restarted)
    assert fit["search_calls"] + trial["search_calls"] + sum(ledger["unspent"]) == 128
    for i, x in enumerate(trial["declined_result"]["starts"]):
        assert (x != fit["attempts"][i]["parameters"]) == (i in restarted)
        assert x["c"] == 0.4
