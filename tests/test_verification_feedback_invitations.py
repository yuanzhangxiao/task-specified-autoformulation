"""Every start and failing invitation counts, with or without good outcomes."""

import pytest

from scripts.verification_feedback import invitations as i
from scripts.verification_feedback import library
from tests.test_verification_feedback_library import sample
from tests.test_verification_feedback_priority import opportunity


def test_allocation_exhaustion_and_static_no_grade():
    p, t, trial = sample()
    trial["result"]["theta"] = [0.1] * 5
    ctl = i.continuation(t, trial)
    assert ctl == i.continuation(t, trial)
    assert len(ctl) == 10 and ctl[0]["seeds"][0] == [0.1] * 5
    m = library.options(library.Task.make(t, p), trial)
    first = i.plan_wave(t, None, "static", None, m, ctl)
    out = {k: {"option": v} for k, v in first["slots"].items()}
    second = i.plan_wave(t, None, "static", {"unread": True}, m, ctl, out)
    both = first["slots"] | second["slots"]
    assert len(both) == 20 and len({v["key"] for v in both.values()}) == 10
    exhausted = i.slots(t, [], 5, ctl)
    assert len(exhausted) == 10 and all(
        v["source"] == "exhausted" for v in exhausted.values()
    )
    with pytest.raises(ValueError):
        i.slots(t, [], 0, [])
    with pytest.raises(ValueError):
        i.checked(t, ctl[0] | {"key": "fake"})
    with pytest.raises(ValueError):
        i.continuation(t, trial | {"result": {"theta": []}})


def test_no_backsliding_on_a_newly_obtained_finding():
    _, p = opportunity()
    won = p | {"checks": [p["checks"][0] | {"status": "consistent"}]}
    assert not i.certified(p, won, p)["protected"]
    assert i.certified(p, p, won)["protected"]
