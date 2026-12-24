"""Test hypothesis-first interpretation without using an example from the study."""

import json

import pytest

from scripts.latent_hybrid import worker
from scripts.latent_predictions import first, first_worker


def source():
    return {
        "background": "Observed light and angular response.",
        "driver": "d",
        "recipient": "a",
        "recipient_quantity": "level",
        "coefficient_of_h": "negative",
        "A": "hidden equation",
        "B": "other equation",
        "scores": [1, 2],
    }


def hypothesis():
    return {
        "name": "Inertial delay",
        "assumption": "A second process mediates the response.",
        "onset": "flat_tangent",
        "doubling": "twice",
        "after": "rising",
    }


def test_conjecture_without_exposing_the_registered_alternatives():
    msg = first.packet(source())
    view = json.loads(msg["messages"][1]["content"])
    assert view["sign_of_effect"] == "negative"
    assert set(view) == {
        "driver",
        "recipient",
        "recipient_quantity",
        "sign_of_effect",
        "background",
    }
    tag = worker.digest(msg)
    plan = {
        "packets": {tag: msg},
        "model": "qwen",
        "revision": worker.MODELS["qwen"][1],
    }
    req = list(first_worker.batch(worker, plan))
    assert len(req) == 4
    assert [r[1]["seed"] for r in req] == [100, 101, 100, 101]
    assert all(r[1]["messages"] == msg["messages"] for r in req)
    assert (
        "reasoning_effort" in req[2][1]
        and not req[0][1]["chat_template_kwargs"]["enable_thinking"]
    )
    msg["schema"] = {}
    with pytest.raises(ValueError):
        list(first_worker.batch(worker, plan))


def test_grammar_keeps_unknowns_and_rejects_duplicate_or_invented_properties():
    schema = first.packet(source())["schema"]
    pair = {"A": hypothesis(), "B": hypothesis() | {"onset": "unknown"}}

    def run(t):
        return first.parse(
            {"content": t, "status": "responded", "finish": "stop"}, schema
        )

    assert run(json.dumps(pair)) == ("valid", pair)
    assert not run('{"A":{},' + json.dumps(pair)[1:])[1]
    for patch in [{"after": "later"}, {"name": " "}, {"extra": "tau"}, {"onset": 123}]:
        assert not run(json.dumps(pair | {"A": hypothesis() | patch}))[1]
    assert first.parse({"status": "responded", "finish": "length"}, schema) == (
        "truncated",
        {},
    )


def test_invariants_retain_partial_and_incompatible_explanations():
    from scripts.latent_predictions import signatures as s

    assert len(set(s.all_pairs())) == 6
    for kind in s.OPERATORS:
        assert s.compatible(s.signature(kind)) == [kind]
    partial = hypothesis() | {"doubling": "unknown"}
    assert s.compatible(partial) == ["serial", "serial_saturating"]
    assert not s.compatible(hypothesis() | {"after": "declining"})
    anything = dict.fromkeys(first.VALUES, "unknown")
    assert s.compatible(anything) == sorted(s.OPERATORS)

    def test(a, b):
        return s.classify({"status": "valid", "pair": {"A": a, "B": b}})

    other = s.signature("single")
    assert test(hypothesis(), partial)["status"] == "overlap"
    assert test(anything, other)["status"] == "overlap"
    assert test(partial, other | {"onset": "jump"})["status"] == "outside"
    forward, reverse = test(partial, other), test(other, partial)
    assert forward["tag"] == reverse["tag"]
    assert forward["reverse"] != reverse["reverse"]
    assert s.parse_key(forward["tag"]) == (["serial", "serial_saturating"], ["single"])
    assert s.classify({"status": "truncated"}) == {"status": "truncated"}
    with pytest.raises(ValueError):
        s.parse_key("serial|serial")


def test_all_claimed_properties_follow_from_operators_not_names():
    from scripts.latent_predictions import dynamics
    from scripts.latent_predictions import signatures as s

    for kind in s.OPERATORS:
        expected = s.signature(kind)
        for level in (0.2, 1.0, 4.0):

            def response(x, t, wave="step", name=kind):
                if name == "serial_saturating":
                    return dynamics.isolated("serial", wave, x / (1 + x), t, 1)
                return dynamics.isolated(name, wave, x, t, 1)

            at = 1e-6
            slope = response(level, at) / at
            assert ("flat_tangent" if slope < 1e-4 else "nonzero_slope") == expected[
                "onset"
            ]
            diff = response(level, 1 + at, "pulse") - response(level, 1, "pulse")
            assert ("rising" if diff > 0 else "declining") == expected["after"]
            ratio = response(2 * level, 50) / response(level, 50)
            assert (
                "twice" if abs(ratio - 2) < 1e-9 else "less_than_twice"
            ) == expected["doubling"]


def test_maximum_guaranteed_order_uses_all_compatible_models():
    from scripts.latent_predictions import measurement as m
    from scripts.latent_predictions import signatures as s

    menu = m.Menu(
        [{"time": list(range(12)), "inputs": {"control": [0] + [1] * 11}}],
        1,
        ["control"],
    )

    def points(v):
        return {"values": list(v) + [0] * (len(menu.index) - len(v)), "gap": 0}

    f = {
        "serial": points([15, 2]),
        "serial_saturating": points([-4, 4]),
        "single": points([0, 1]),
    }
    tag = s.canon(["single"], ["serial", "serial_saturating"])[0]
    row = s.select(menu, f, 2.0, tag)
    assert row["margin"] == 0.5 and row["test"]["statistic"] == "maximum"
    assert row["higher"] == "left"
    f["serial_saturating"] = points([-4, -2])
    assert s.select(menu, f, 2.0, tag)["issue"] == "no_separation"
    assert s.select(menu, {}, 2.0, tag)["issue"] == "simulation"
