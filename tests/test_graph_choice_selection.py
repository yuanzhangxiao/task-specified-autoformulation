"""The merged selection does not see the requested input or its outcomes."""

import pytest

from scripts.graph_choice import policy, selection


def contrast(driver, matched=True):
    return {
        "driver": driver,
        "on": "b",
        "off": "a",
        "target": "x",
        "resolved": matched,
        "adequate": True,
    }


def state(p=True, w=True, nmse=1.0, count=0):
    return {
        "nmse": nmse,
        "changes": [contrast("p", p), contrast("w", w)],
        "domains": [],
        "misses": {"x": count},
    }


def test_preserve_secondary_and_disclose_primary_tradeoff():
    before = state()
    good = state(nmse=0.5)
    assert selection.compare(before, good, "p")["strict"]
    after = selection.compare(before, state(False, nmse=0.9), "p")
    assert after["accept"] and not after["strict"]
    assert after["lost"] == [["p", "b", "a", "x", "resolved"]]
    bad = selection.compare(before, state(w=False, nmse=0.1), "p")
    assert not bad["accept"] and "another_intervention" in bad["reasons"]
    for case in [before, good | {"domains": ["x"]}, good | {"misses": {"x": 1}}]:
        assert not selection.compare(before, case, "p")["accept"]
    with pytest.raises(ValueError):
        selection.compare(before, good | {"changes": []}, "p")


def model(loss, stress):
    return {
        "optimizer": {
            "selection": {
                "nmse": loss,
                "command_change": stress,
                "plateau_penalty": 0.0,
                "risk": loss + stress,
            }
        }
    }


def test_select_one_loop_and_charge_instability():
    a, b = model(0.3, 0.02), model(0.25, 0.2)
    assert not selection.cycle(a, a)["accept"]
    assert not selection.cycle(a, b)["accept"]
    assert selection.cycle(b, a)["strict"]
    b["optimizer"]["selection"]["risk"] = 1.0
    with pytest.raises(ValueError):
        selection.cycle(a, b)


def test_forecast_fallback_does_not_reverse_an_unfavorable_selection():
    record = {
        "method": "original",
        "previous": "simple",
        "attempts": {"original": {}, "simple": {}},
        "fallback_after_failure": False,
        "design": "input",
    }
    decision = {"name": "compact", "review": {"accept": True, "strict": False}}
    result = policy.route(record, decision, {"status": "forecast"})
    assert result["methods"] == {
        "prior": "simple",
        "panel": "original",
        "selected": "compact",
        "challenger": "compact",
        "strict": "original",
    }
    assert "compact" not in record["attempts"]
    failure = policy.route(record, decision, {"status": "failed"})
    assert (
        failure["methods"]["selected"] == "original" and failure["failed"] == "compact"
    )
    decision["review"]["accept"] = False
    assert (
        policy.route(record, decision, {"status": "forecast"})["methods"]["selected"]
        == "original"
    )
    with pytest.raises(ValueError):
        policy.route(record, decision, None)
