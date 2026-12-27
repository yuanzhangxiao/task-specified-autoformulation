"""A role symbol is a name, never executable text."""

import json

import pytest

from scripts.effect_verifier import language as q

NAMES = {"y1": "current", "u1": "pressure"}
TEXT = "A mechanical damper may buffer an input."


def trial(*rows, end="stop"):
    return q.decode(
        {"finish": end, "content": json.dumps({"items": rows, "coverage": "complete"})},
        NAMES,
        TEXT,
    )


def test_permitted_endpoints_and_reordering():
    for k in q.choices({"u1": "a", "y1": "b", "y2": "c"}):
        assert q.Atom.read(k).code() == k
    for key in (
        "y1/y1/opposition",
        "u1/y1/weakening",
        "u1/u1/path",
        "z1/y1/path",
        "x",
        "u1/y1/bad",
    ):
        with pytest.raises(ValueError):
            q.Atom.read(key)
    for k in ({}, {"u1": "a"}, {"u[0]": "a", "y1": "b"}, {"y1": ""}):
        with pytest.raises(ValueError):
            q.packet(k, TEXT)
    packet = q.packet(NAMES, TEXT)
    reverse = q.packet(NAMES, TEXT, reverse=True)
    assert packet["schema"] == reverse["schema"]
    assert (
        packet["messages"][0] != reverse["messages"][0]
        and packet["messages"][1] == reverse["messages"][1]
    )


def test_decode_role_and_literal_span():
    r = {"property": "u1/y1/upstream", "role": "optional", "quote": "damper may buffer"}
    assert trial(r)["status"] == "parsed"
    assert trial(r, r)["status"] == "duplicate"
    assert trial(r | {"role": "I say so"})["status"] == "invalid"
    assert trial(r | {"property": "u2/y1/upstream"})["status"] == "invalid"
    assert trial(r | {"quote": "garbage"})["status"] == "ungrounded"
    assert trial(r | {"run": "do something"})["status"] == "invalid"
    assert trial(r, end="length")["status"] == "unfinished"
    assert (
        q.decode(
            {
                "finish": "stop",
                "content": '{"items":[],"items":[],"coverage":"complete"}',
            },
            NAMES,
            TEXT,
        )["status"]
        == "invalid"
    )
