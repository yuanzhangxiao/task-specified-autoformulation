"""Regressions of training protections and evidence-based ordering."""

from copy import deepcopy

from scripts.shape_response import criteria


def control():
    item = {
        "driver": "a",
        "target": "y",
        "on": "on",
        "off": "off",
        "adequate": True,
        "resolved": True,
    }
    before = {
        "changes": [item],
        "per_target": {"y": 0.12},
        "misses": {"y": 3},
        "nmse": 0.12,
        "domains": [],
    }
    after = deepcopy(before)
    after.update(misses={"y": 0}, nmse=0.05, per_target={"y": 0.05})
    return before, after


def test_no_changed_adequate_response_or_physical_violation():
    a, b = control()

    def check():
        return criteria.review(a, b, {"max_change_sd": 0.0})

    assert check()["reasons"] == []
    b["changes"][0]["resolved"] = False
    assert check()["reasons"] == ["previous_response"]
    b["domains"] = ["negative"]
    b["misses"]["y"] = 4
    b["per_target"]["y"] = 0.2
    assert check()["reasons"] == [
        "sampled_bound",
        "whole_event",
        "peak_count_or_timing",
        "previous_response",
    ]
    assert (
        "contrast_changed" in criteria.review(a, b, {"max_change_sd": 0.1})["reasons"]
    )


def test_matched_drivers_protect_different_other_inputs_and_starts():
    rows = [
        {"inputs": {"a": [0.0, 1.0], "b": [q, 1.0]}, "time": [0.0, 2.0]}
        for q in [1.0, 2.0]
    ]
    curves = [{"y": [1.0, 3.0]}, {"y": [1.0, 1.0]}]
    prior = [{"y": [0.0, 2.0]}, {"y": [0.0, 1.0]}]
    out = criteria.protected(rows, curves, prior, {"y": 2.0}, {"driver": "a"})
    assert out == {"matching_schedule_pairs": 1, "max_change_sd": 0.5}


def test_ranking_prefers_simpler_fit_when_close_and_ignores_invalid_scores():
    def trial(loss, cost, q, miss=1):
        return {
            "metrics": {
                "losses": loss,
                "nmse": sum(loss) / 2.0,
                "misses": {"y": miss},
                "resolved": 1,
            },
            "complexity": cost,
            "review": {"reasons": q},
        }

    v = {
        "a": trial([0.01, 0.03], 8, []),
        "b": trial([0.03, 0.02], 4, []),
        "c": trial([0.0, 0.01], 3, ["previous_response"], 0),
        "d": {"failure": "nonfinite"},
    }
    assert criteria.choose(v) == "b"
    assert criteria.choose(v, relax=True) == "c"
    assert criteria.choose(v, include=lambda r: False) is None
