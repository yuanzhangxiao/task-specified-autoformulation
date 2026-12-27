"""The forecast is external to the optional presentation of unresolved hypotheses."""

from dataclasses import replace

import pytest

from scripts.flow_verifier import observable as rule
from tests.test_flow_verifier_tables import option


def fit(name, loss, x, y, status="unresolved"):
    c = option(name, loss, 3, status)
    f = c.findings[0] | {
        "kind": "opposing_recovery",
        "evidence": {
            "matched": len(x),
            "expected": x,
            "fitted": y,
            "reproduced": sum(bool(a and a == b) for a, b in zip(x, y, strict=True)),
        },
    }
    return replace(c, findings=(f,))


def test_separate_provisional_lead_requires_a_reproduced_response():
    a = fit("a", 0.01, [1, 0, -1], [0, 1, -1])
    b = fit("b", 0.04, [1, 0, -1], [1, -1, -1])
    c = fit("c", 0.001, [1, 0, -1], [1, 1, -1], "conflict")
    r = rule.present([a, b, c], True)
    assert r["choice"]["key"] == "b" and r["status"] == "provisional"
    assert r["previous"]["key"] == "a"
    assert r["all_observations"]["a"]["responses"][0]["failed_steps"] == [0]
    assert rule.present([a, c], True)["status"] == "withheld"
    assert rule.present([a, b, c], False)["status"] == "interpretation_gap"
    assert rule.present([c], True)["status"] == "all_conflict"
    assert (
        rule.present([a, fit("d", 1, [1], [1], "consistent")], True)["status"]
        == "supported"
    )


def test_findings_cannot_be_improved_by_unknown_or_contrary_observations():
    a = fit("a", 0.1, [0, 0], [1, -1])
    assert rule.present([a], True)["status"] == "withheld"
    b = fit("b", 0.1, [-1, 1], [1, 1])
    assert rule.screen(b)["responses"][0]["opposite"] == 1
    assert rule.screen(option("c", 1, 1, "unresolved"))["admissible"]
    b.findings[0]["role"] = "optional"
    assert rule.screen(b)["admissible"]
    a.findings[0]["evidence"]["matched"] = 1
    with pytest.raises(ValueError, match="Unpaired"):
        rule.screen(a)
    with pytest.raises(ValueError, match="Support"):
        rule.present([fit("d", 0.01, [1], [0], "consistent")], True)
