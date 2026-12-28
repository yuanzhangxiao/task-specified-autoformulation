"""Adversarial sibling switch contributed by the independent review."""

import pytest

from scripts.model_discovery import protect
from scripts.verification_feedback import choices, decisions
from tests.test_verification_feedback_decisions import reading


def cell(loss, size, status):
    return {
        "loss": loss,
        "cost": [1, size, 0],
        "checks": [
            {
                "source": "*",
                "target": "*",
                "role": "required",
                "kind": "formal_paths",
                "veto": False,
                "missing": [],
                "status": "consistent",
            },
            reading("path", status, "signed_route")
            | {"kind": "negative_path", "source": "u1", "target": "y1"},
            reading("path")
            | {
                "kind": "common_loss",
                "actor": "internal",
                "source": "y1",
                "target": "y1",
            },
        ],
    }


@pytest.mark.parametrize("covered", [True, False])
def test_new_minimum_cannot_promote_a_conflicting_sibling(covered):
    old = {"start": cell(1.04, 3, "consistent"), "other": cell(1.0, 4, "conflict")}
    first = decisions.select(old, covered)["complete"]
    assert first["primary"]["key"] == "start"
    case = {
        "selection": "start",
        "rows": old,
        "jobs": {"start": ["primary"]},
        "covered": covered,
    }
    child = cell(0.96, 5, "consistent")
    changes = decisions.differences(old["start"]["checks"], child["checks"])
    jobs = {"child": {"assessment": child, "change": changes}}
    original = choices.merge(case, "start", jobs)["complete"]
    assert original["primary"]["key"] == "other"
    result, audit = protect.choose(case, jobs)
    assert audit["unrestricted"] == "other"
    assert list(audit["excluded"]) == ["other"]
    assert result["complete"]["band"] == original["band"]
    assert result["complete"]["primary"]["key"] == "child"
    # The unchanged winner survives when the new candidate is already worse.
    child["loss"] = 1.1
    result, _ = protect.choose(case, jobs)
    assert result["complete"]["primary"]["key"] == "start"


def test_additional_correct_contrasts_can_mask_an_event_loss():
    def example(fitted):
        return [{"evidence": {"expected": [1, -1, 1], "fitted": fitted}}]

    result = protect.event_changes(example([1, 0, 0]), example([0, -1, 1]))
    assert [v["now_matched"] for v in result] == [False, True, True]
    assert result[0]["contrast"] == 0
