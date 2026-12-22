"""Supplied channel sensitivity is a post-selection model diagnostic."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.coupled_revision import channel


def design():
    off = {
        "initial": {"q": 1},
        "inputs": {"u": [0, 1], "x": [0, 0]},
        "auxiliaries": {"w": [0, 2]},
        "time": [0, 1],
        "covariates": {},
    }
    on = deepcopy(off)
    on["inputs"]["u"][-1] = 3
    on["auxiliaries"]["w"][-1] = 5
    pair = {
        "off": "a",
        "on": "b",
        "driver": "u",
        "changed_auxiliaries": ["w"],
        "target": "q",
        "peak_time": 1,
        "start": 1,
        "mandatory": False,
        "observed": 14,
        "predicted": 13,
    }
    return off, on, pair


def test_cross_one_input_only():
    off, on, pair = design()
    a, b = channel.cross(off, on, pair)
    assert a["inputs"] == on["inputs"] and b["inputs"] == off["inputs"]
    assert a["auxiliaries"] == off["auxiliaries"]
    assert b["auxiliaries"] == on["auxiliaries"]
    assert (off, on, pair) == design()


@pytest.mark.parametrize(
    "invalid", ["start", "other", "labels", "metadata", "no_change"]
)
def test_unmatched_schedule_rejected(invalid):
    off, on, pair = design()
    if invalid == "start":
        on["initial"]["q"] = 42
    if invalid == "other":
        on["inputs"]["x"][-1] = 1
    if invalid == "labels":
        off["observed"] = {"q": [1, 2]}
    if invalid == "metadata":
        pair["changed_auxiliaries"] = []
    if invalid == "no_change":
        on["inputs"] = off["inputs"]
    with pytest.raises(ValueError):
        channel.cross(off, on, pair)


def test_interaction_keeps_both_orders():
    # Response q = 1 + u*w. The effect of changing u depends on w.
    _, _, p = design()
    items = [[1, v] for v in (3, 7, 6, 16)]
    s = channel.decompose(*items, p, [0, 1])
    assert s["driver_at_off"] == 4 and s["driver_at_on"] == 10
    assert s["interaction"] == 6
    assert s["total"] == s["driver_at_on"] + s["aux_at_off"] == 13
    assert s["total"] == s["driver_at_off"] + s["aux_at_on"] == 13
    with pytest.raises(ValueError, match="differs"):
        channel.decompose(*items, p | {"predicted": 0}, [0, 1])
    with pytest.raises(ValueError, match="Invalid"):
        channel.decompose(*items[:3], [1, float("nan")], p, [0, 1])


def test_zero_response_is_distinct_from_failed_mixed_queries(monkeypatch):
    off, on, p = design()
    model = {
        "model": {"theta": 3},
        "review": {"report": {"contrasts": {"pairs": [p]}}},
    }
    row = {
        "training_only": True,
        "curves": [
            {"id": k, "forecast": {"parent": {"q": [1, v]}, "A": {"q": [1, v]}}}
            for k, v in (("a", 3), ("b", 16))
        ],
        "requests": [off, on],
        "parent": {"base": model},
        "arms": {"A": model},
        "record": {"dependencies": {"q": ["q", "w"]}},
    }

    def simulate(*args):
        return [({"q": [1, v]}, []) for v in (3, 16)]

    monkeypatch.setattr(channel, "_mixed", simulate)
    output = channel.measure(row)
    assert output["distinct"] == 1
    p = output["pairs"][0]
    assert not p["path"]
    assert p["by_arm"]["parent"]["driver_at_on"] == 0
    assert p["by_arm"]["A"]["driver_at_off"] == 0
    monkeypatch.setattr(channel, "_mixed", lambda *args: [(None, ["domain/q"])] * 2)
    arm = channel.measure(row)["pairs"][0]["by_arm"]["A"]
    assert arm == {"unresolved": ["domain/q"]}
    with pytest.raises(ValueError, match="training"):
        channel.measure(row | {"training_only": False})


def test_path_is_a_shortest_declared_route_only():
    links = {"y": ["x", "y", "z"], "x": ["x", "z"], "z": ["u", "x"]}
    assert channel.path_to(links, "u", "y") == ["u", "z", "y"]
    assert not channel.path_to(links, "r", "y")
