"""Pair whole systems before resampling. Keep fallbacks in the denominator."""

import pytest

from scripts.robust_transfer import statistics as stats


def toy():
    cells = {}
    for i in range(4):
        case = {}
        for arm in stats.ALL:
            for rep, tag in enumerate(stats.labels(arm)):
                loss = 1 + i + (rep - 1 if arm in stats.MULTIPLE else 0)
                fail = arm == "routed" and rep == 1 and i == 2
                if fail:
                    loss += 9
                event = {
                    "fallback": fail,
                    "supported": not fail,
                    "route": "persistence" if fail else "primary",
                    "nmse": loss,
                }
                case[tag] = {
                    "nmse": loss,
                    "events": {"a": event},
                    "effects": {key: {"nmse": 2 * loss} for key in ("A", "B")},
                }
        cells[str(i)] = case
    return cells, {"0": "first", "1": "first", "2": "second", "3": "second"}


def test_paired_error_uses_one_weight_per_system_and_all_fallback_errors():
    cases, families = toy()
    v = stats.summarize(cases, families)
    assert len(v["methods"]) == 18 and len(v["comparisons"]) == 17
    n = v["methods"]["routed"]
    assert n["mean"] == 3.25 and n["events"] == 12 and n["supported"] == 11
    assert n["contributions"]["persistence"] == 1
    pair = v["comparisons"]["combined-routed"]
    assert pair["nmse"]["mean_change"] == -0.75
    assert pair["nmse"]["rep_mean_changes"] == [0, -2.25, 0]
    assert pair["nmse"]["sensitivity"]["leave_range"] == [-1.5, 0]
    assert pair["A"]["mean_change"] == -1.5
    assert pair["coverage"]["counts"]["support_gained"] == 1
    assert pair["coverage"]["mean_shift_by_transition"]["persistence->primary"] == -0.75
    assert v["comparisons"]["combined-algorithm_library"]["nmse"]["mean_change"] == 0
    assert v["methods"]["algorithm_library"]["events"] == 4


def test_controls_without_any_change_fail_closed_on_missing_or_wrong_label():
    cases, families = toy()
    cases["1"].pop("combined.s1")
    with pytest.raises(ValueError, match="Incomplete"):
        stats.summarize(cases, families)
    with pytest.raises(ValueError, match="Unknown"):
        stats.labels("tuned")
