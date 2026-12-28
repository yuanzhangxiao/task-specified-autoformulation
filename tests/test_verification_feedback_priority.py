"""A grade-blind control, progress updates and an actual second branch."""

from dataclasses import asdict

import pytest

from scripts.verification_feedback import decisions, priority
from tests.test_verification_feedback_decisions import reading


def opportunity():
    c = reading("route_via", "conflict", "no_ordered_route")
    menu = {"claims": [asdict(decisions.claim(c))], "options": {}}
    for k, f in enumerate(["transform", "drive", "join"]):
        name = str(k)
        menu["options"][name] = {
            "key": name,
            "family": f,
            "miss": [],
            "floor": 0,
            "distance": {"total": k + 1},
            "screen": None,
            "source": "local",
            "cost": [1, 3, 0],
        }
    return menu, {"grade": "conflicting", "checks": [c], "cost": [1, 2, 0], "loss": 0.2}


def test_evidence_can_change_nominations_with_same_menu_and_preserve_screen():
    m, r = opportunity()
    opts = priority.choose(m, set(), 1)
    assert opts[0]["family"] == "transform"
    assert priority.choose(m, set(), 1, evidence=r)[0]["family"] == "drive"
    alt = m | {"options": dict(reversed(m["options"].items()))}
    assert opts == priority.choose(alt, set(), 1)
    assert priority.choose(m, {"1"}, 1, evidence=r)[0]["family"] == "join"
    m["options"]["1"]["miss"] = [0]
    assert priority.choose(m, set(), 1, evidence=r)[0]["family"] == "join"
    with pytest.raises(ValueError):
        priority.choose(m, set(), 1, history=({},))


def test_partial_progress_can_trigger_a_second_edit_but_prior_success_is_protected():
    _, parent = opportunity()

    def endpoint(grade, status):
        return {
            "option": {"model": {}, "family": "drive"},
            "assessment": parent
            | {
                "grade": grade,
                "checks": [reading("route_via", status, "activity_or_orientation")],
            },
            "change": {"protected": True},
        }

    trial = endpoint("unresolved", "unresolved")
    assert priority.branch(parent, {"a": trial}) == "a"
    hit = endpoint("supported", "consistent")
    assert not priority.branch(parent, {"a": trial, "b": hit})
    assert priority.history(parent, {"a": hit})[0]["success"]
    trial["change"]["protected"] = False
    assert not priority.branch(parent, {"a": trial})


@pytest.mark.parametrize("feedback", [True, False])
def test_missing_error_cannot_outrank_a_measured_error_in_the_same_group(feedback):
    menu, r = opportunity()
    a, b, c = menu["options"].values()
    for x in (a, b, c):
        x.update(family="join")
    b["screen"] = 1.3
    c["screen"] = 0.0
    evidence = r if feedback else None
    assert priority.choose(menu, set(), 3, evidence=evidence) == [c, b, a]
    assert priority.choose(menu, {"1", "2"}, 1, evidence=evidence) == [a]
    # A genuinely better scientific tier still takes precedence.
    b["miss"] = c["miss"] = [0]
    assert priority.choose(menu, set(), 3, evidence=evidence) == [a, c, b]
