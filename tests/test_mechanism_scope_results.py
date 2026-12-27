"""Check paired denominators and solver diagnostics independently of scores."""

import pytest

from scripts.mechanism_scope import comparison, results


def test_rollups_preserve_all_slots_and_fallbacks():
    arms = {"one": {"key": "a", "supported": True}}
    events = [
        {
            "policy": "one",
            "model": "a",
            "slot": n,
            "validation_nmse": n,
            "fallback": n == 2,
        }
        for n in (1, 2)
    ]
    checks = {1: {"a": {"y": {"max_sd": 0.042}}}, 2: {"a": None}}
    row = results.rollups(arms, events, checks)["one"]
    assert (
        row["validation"],
        row["solver_count"],
        row["solver_max"],
        row["fallbacks"],
    ) == (1.5, 1, 0.042, 1)
    for invalid in (
        events[:1],
        events[:1] * 2,
        [events[0], events[1] | {"model": "b"}],
        [],
    ):
        with pytest.raises(ValueError):
            results.rollups(arms, invalid, checks)


def _system(key, loss, count):
    entry = {
        "key": "a",
        "loss": loss,
        "supported": True,
        "validation": loss,
        "fallbacks": 0,
    }
    charges = {
        g: {"more": {"attempts": count, "eligible": count - 1, "calls": 3, "audits": 1}}
        for g in comparison.GROUPS
    }
    return {
        "key": key,
        "table": {
            g + "/" + p: entry.copy()
            for g in results.PRIMARY
            for p in ("primary", "reference")
        },
        "charges": charges,
        "assignments": [{}] * count,
        "pool": {g: {"supported": 1} for g in comparison.GROUPS},
    }


def test_summary_counts_systems_equally_and_checks_individual_matching():
    rows = [_system("a", 1, 3), _system("b", 3, 1)]
    rows[1]["table"]["combined/primary"] |= {"supported": False, "key": "b"}
    result = results.summary(rows)
    arm = result["combined"]
    assert (arm["n"], arm["supported"], arm["mean"], arm["switched"]) == (2, 1, 2, 1)
    assert arm["work"]["attempts"] == 4
    assert arm["systems_with_supported_choice"] == 2
    assert arm["same_as_previous"] == 1
    with pytest.raises(ValueError, match="duplicated"):
        results.summary([rows[0], rows[0]])
    rows[0]["charges"]["combined"]["more"]["attempts"] -= 1
    rows[1]["charges"]["combined"]["more"]["attempts"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        results.summary(rows)
