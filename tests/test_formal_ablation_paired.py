"""No cancellation, no survivor bias and two different weighting conventions."""

import pytest

from scripts.formal_ablations import paired


def _item(value, passes=(True, False), panel="a"):
    checks = [
        {"row": i, "output": 0, "tests": {"end": {"ok": v}}}
        for i, v in enumerate(passes)
    ]
    return {
        "panel": panel,
        "scales": {"t": 1},
        "events": [{"event": str(i), "nmse": value} for i in range(len(passes))],
        "summary": {"mean": value},
        "diagnostics": {
            "shapes": checks,
            "targets": ["t"],
            "contrasts": {"pairs": []},
            "landmarks": [],
        },
    }


def test_equal_total_does_not_hide_losses():
    record = paired.compare_task(_item(0.1), _item(0.098, (False, True)))
    assert record["material"] == "tied" and record["raw"] == "lower"
    assert record["changes"]["feature"] == {
        "from": 1,
        "to": 1,
        "gained": 1,
        "lost": 1,
        "total": 2,
    }
    with pytest.raises(ValueError):
        paired.compare_task(_item(0.1), _item(0.1, panel="b"))
    with pytest.raises(ValueError):
        paired.transitions({"a": True}, {"b": True})


def test_omitted_operations_still_enter_the_denominator():
    src = {"a": _item(1), "b": _item(1), "c": _item(1, panel="c")}
    dst = {"a": _item(0.1), "b": src["b"], "c": _item(1.3, panel="c")}
    test = {k: {"eligible": k != "c", "details": {"ask": k == "b"}} for k in src}
    result = paired.contrast(src, dst, test, proposal=True)["subsets"]
    assert result["all"]["material"] == {"lower": 1, "tied": 1, "higher": 1}
    assert result["all"]["delta"] == pytest.approx(-0.2)
    assert result["all"]["panel_delta"] == pytest.approx(-0.075)
    assert result["opportunity"]["variants"] == 2
    assert result["requested"]["material"]["tied"] == 1
    assert result["requested"]["panel_range_without_one"] is None
    with pytest.raises(ValueError):
        paired.contrast(src, {}, test, proposal=True)


def test_strictly_beyond_the_tolerance():
    assert paired.classify(0, 0.0001) == "tied"
    assert paired.classify(0, 0.00010001) == "higher"
    assert paired.classify(1.049, 1) == "tied"
    assert paired.classify(1.051, 1) == "lower"
    assert paired.describe({}) == {"variants": 0, "panels": 0}


def test_refit_success_counts_as_exposure_even_if_graph_is_not_tried():
    tasks = {
        "refit_ok": {"eligible": False, "by_stage": {"focused": {"slots": 2}}},
        "no_issue": {"eligible": False, "by_stage": {"focused": {"slots": 0}}},
        "graph": {"eligible": True, "by_stage": {"focused": {"slots": 2}}},
    }
    ledger = {"no_route": tasks}
    eligible = paired.opportunities("focused", ledger)
    assert {k for k, v in eligible.items() if v["eligible"]} == {"refit_ok", "graph"}
    assert paired.opportunities("no_route", ledger) == tasks
