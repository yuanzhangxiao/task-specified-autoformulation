"""Forecast promotion uses the registered F and S events and the triggering turns."""

from copy import deepcopy

import pytest

from autoformalism.research.memory_forecast_selection import select_forecasts


def panel(event, flags, loss):
    return {
        "events": {
            event: {"features": dict(zip("abc", flags, strict=True)), "nmse": loss}
        }
    }


def row(
    kind,
    *,
    start="candidate",
    cost=0,
    f=(True, False, False),
    s=(True, True, None),
    loss=0.05,
    turn=True,
):
    return {
        "kind": kind,
        "start": start,
        "cost": cost,
        "fitting": panel("train_001", f, loss),
        "selection": panel("train_002", s, loss),
        "turns_reproduced": turn,
    }


def test_strict_can_select_no_memory_refit_and_excludes_original_control():
    passed = {"f": (True, True, True)}
    rows = {
        "predecessor": row("retain"),
        "perfect_control": row("retain", start="original", loss=0, **passed),
        "lag": row("lag", cost=4, loss=0.01, **passed),
        "scalar_refit": row("scalar", cost=0, loss=0.07, **passed),
    }
    decision = select_forecasts(rows, ["candidate"])
    assert decision["strict"] == ["lag", "scalar_refit"]
    assert decision["selected"] == "scalar_refit"
    assert decision["reason"] == "strict_adequacy"
    assert decision["selected_kind"] == "scalar"
    assert decision["diagnostics"]["perfect_control"]["strict"]
    assert decision["diagnostics"]["perfect_control"]["control_only"]
    assert decision["eligible_improvements"] == ["lag", "scalar_refit"]


def test_protected_promotion_prioritizes_repairs_before_cost_and_nmse():
    # Comparisons use the retained parent on its own events, including earlier
    # successes in F, rather than aggregate failure count or an archival parent.
    first = "one"
    second = "two"
    common = (True, True, False)
    rows = {
        "p1": row("retain", start=first),
        "p2": row("retain", start=second, f=(False, False, False)),
        "cheap_scalar": row("scalar", start=first, cost=0, f=common, loss=0.01),
        "lag": row("lag", start=second, cost=7, f=common, loss=0.09),
        "trades_checks": row("lag", start=first, f=(False, True, True), loss=0.01),
        "loses_selection": row("lag", start=first, f=common, s=(True, False, None)),
        "misses_limit": row("lag", start=second, f=common, loss=0.11),
    }
    decision = select_forecasts(rows, [first, second])
    assert decision["selected"] == "lag"
    assert decision["reason"] == "protected_improvement"
    assert decision["strict"] == []
    assert decision["eligible_improvements"] == ["cheap_scalar", "lag"]
    assert decision["diagnostics"]["trades_checks"]["lost"] == [["train_001", "a"]]
    assert decision["diagnostics"]["lag"]["repaired"] == [
        ["train_001", "a"],
        ["train_001", "b"],
    ]


def test_turn_witness_is_a_promotion_gate_but_parent_may_be_retained():
    rows = {
        "p": row("retain", turn=False),
        "lag_missing": row("lag", f=(True, True, True)),
        "scalar_vetoed": row("scalar", f=(True, True, True), turn=False),
        "lag_misses_turn": row("lag", f=(True, True, False), turn=False),
    }
    del rows["lag_missing"]["turns_reproduced"]
    decision = select_forecasts(rows, ["candidate"])
    assert decision["reason"] == "retained_parent"
    assert decision["selected"] == "p"
    assert decision["strict"] == decision["eligible_improvements"] == []
    assert decision["diagnostics"]["lag_missing"]["strict_shapes"]
    assert not decision["diagnostics"]["lag_missing"]["strict"]
    rows["lag_missing"]["turns_reproduced"] = True
    assert select_forecasts(rows, ["candidate"])["selected"] == "lag_missing"


def test_stable_ties_abstentions_and_partial_forecast_failures():
    rows = {
        "pB": row("retain", start="b", f=(True, True, True), cost=2),
        "pA": row("retain", start="a", f=(True, True, True), cost=2),
    }

    def choose(data):
        return select_forecasts(data, ["a", "b"])

    assert choose(rows)["selected"] == "pA"
    assert choose(dict(reversed(rows.items()))) == choose(rows)
    assert select_forecasts({}, [])["selected"] is None
    for r in rows.values():
        r["fitting"]["events"]["train_001"] = {"error": "numerical overflow"}
    decision = choose(rows)
    assert decision["reason"] == "no_qualified_parent"
    assert decision["selected"] is None
    assert decision["diagnostics"]["pA"]["failed_forecasts"] == ["train_001"]


def test_uses_event_scores_and_never_confirmation_or_summary_metrics():
    rows = {"p": row("retain"), "lag": row("lag", f=(True, True, True))}
    result = select_forecasts(rows, ["candidate"])
    for r in rows.values():
        r["confirmation"] = object()
        r["selection"].update(mean_nmse=1e20, failed_features=10000)
        r["fitting"]["lost_parent_passes"] = list("untrusted aggregate")
    assert select_forecasts(rows, ["candidate"]) == result


def test_registration_and_feature_applicability_are_verified():
    rows = {"p": row("retain"), "p2": row("retain")}
    with pytest.raises(ValueError, match="Multiple retained"):
        select_forecasts(rows, ["candidate"])
    rows["p2"]["kind"] = "lag"
    bad = deepcopy(rows)
    bad["p2"]["selection"]["events"]["train_002"]["features"]["c"] = False
    with pytest.raises(ValueError, match="applicability"):
        select_forecasts(bad, ["candidate"])
    bad = deepcopy(rows)
    for r in bad.values():
        r["selection"] = r["fitting"]
    with pytest.raises(ValueError, match="disjoint"):
        select_forecasts(bad, ["candidate"])
    with pytest.raises(ValueError, match="eligible start"):
        select_forecasts(rows, ["fresh"])
    rows["p2"]["fitting"]["events"] = {"test_000": {"error": "failed"}}
    with pytest.raises(ValueError, match="complete registered"):
        select_forecasts(rows, ["candidate"])
