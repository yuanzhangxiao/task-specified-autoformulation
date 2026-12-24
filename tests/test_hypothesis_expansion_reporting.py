"""Offline rendering and coverage for complete and incomplete paired trials."""

import json

import pytest

from scripts.hypothesis_expansion import analysis, catalog, certificate, publish


def test_escaped_json_remains_data():
    payload = {"reply": "</script><img onerror=bad>&\u2028"}
    saved = publish.render(payload, "__PAYLOAD__")
    assert "<" not in saved and "&" not in saved
    assert json.loads(saved) == payload
    with pytest.raises(ValueError):
        publish.render(payload, "bad")


def test_combined_expansion_and_new_requests_are_separate():
    claim = {
        "onset": "flat_tangent",
        "doubling": "more_than_twice",
        "after": "declining",
    }
    other = {"onset": "nonzero_slope", "doubling": "twice", "after": "declining"}
    plan = {
        "mapping": {"key": "field"},
        "slots": [
            {
                "claim": claim,
                "side": "A",
                "calls": {"primary": "p", "direct": "d"},
                "role": "field",
                "mode": "direct",
                "seed": 100,
                "old": [],
            },
            {
                "claim": other,
                "side": "B",
                "calls": {},
                "role": "field",
                "mode": "direct",
                "seed": 100,
                "old": ["single"],
            },
        ],
    }
    eq = certificate.original()["single"] | {"readout": "v**3"}
    db = catalog.analyze(
        plan, {"d": {"status": "proposed", "row": eq}, "p": {"status": "truncated"}}
    )
    assert analysis.offer_stats(db)["qwen"]["beyond_menu_shapes"] == 1
    assert analysis.scope(db)["library_all_signatures"]["distinct"] == 1
    pairs = [
        {
            "arm": "two",
            "mode": "direct",
            "prior": b,
            "pair": {"A": claim, "B": other},
            "seed": 100 if b else 102,
            "role": "field",
        }
        for b in [True, False]
    ]
    test = analysis.transfer(db, pairs)["two"]
    assert test["direct"]["pairs"] == test["qwen"]["distinct"] == 1
    assert test["primary"]["distinct"] == 0
