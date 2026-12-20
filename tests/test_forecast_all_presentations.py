"""Equivalence must hold over the entire packet under a single role-preserving map."""

import pytest

from scripts.forecast_all import presentations


def _event(name, a, b):
    return {
        "trajectory_id": name,
        "time": [0, 1],
        "targets": {"x": [1, 2]},
        "auxiliaries": {},
        "inputs": {"a": [a, a], "b": [b, b]},
        "covariates": {"h": 7},
    }


def test_whole_channels_must_match_in_the_same_roles():
    a, b = _event("one", 1, 2), _event("two", 3, 4)
    reference = presentations.signature([a, b])
    renamed = [
        q | {"inputs": {"new": q["inputs"]["b"], "other": q["inputs"]["a"]}}
        for q in (b, a)
    ]
    assert presentations.signature(renamed) == reference
    assert presentations.signature([a, _event("two", 4, 3)]) != reference
    assert (
        presentations.signature(
            [q | {"auxiliaries": q["inputs"], "inputs": {}} for q in (a, b)]
        )
        != reference
    )
    assert (
        presentations.signature(
            [q | {"inputs": dict(q["inputs"], extra=q["inputs"]["b"])} for q in (a, b)]
        )
        != reference
    )
    with pytest.raises(ValueError, match="distinct"):
        presentations.signature([a, a])
    with pytest.raises(ValueError, match="Role"):
        presentations.signature([a, b | {"inputs": {}}])


def test_average_presentations_without_choosing_the_better_one():
    variants = {
        "a": [_event("u", 1, 2)],
        "b": [_event("u", 2, 1)],
        "c": [_event("u", 3, 4)],
    }
    events = [
        {
            "packet": name,
            "event": "u",
            "fold": "0",
            "nmse": {"primary": loss, "reference": None},
        }
        for name, loss in zip(variants, [1, 5, 7], strict=True)
    ]
    result = presentations.compare(variants, events)
    assert result["groups"] == [["a", "b"], ["c"]]
    assert result["requests"] == 3 and result["group_events"] == 2
    assert result["statistics"]["primary"]["mean"] == 5
    assert result["statistics"]["reference"]["undefined"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        presentations.compare(variants, [*events, events[0]])
    events[0]["fold"] = "2"
    with pytest.raises(ValueError, match="omissions"):
        presentations.compare(variants, events)
