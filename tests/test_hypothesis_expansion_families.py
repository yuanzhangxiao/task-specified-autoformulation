"""Propose formulas only where none of the existing equations applies."""

import json

import pytest

from scripts.hypothesis_expansion import families as f
from scripts.latent_hybrid import worker
from scripts.latent_predictions import first, signatures


def test_exact_scope_deduplication_and_unrelated_domain():
    text = first.packet(
        {
            "driver": "light",
            "recipient": "current",
            "recipient_quantity": "rate",
            "coefficient_of_h": -1,
            "background": "An optical sensor has unknown dynamics.",
        }
    )
    claim = signatures.signature("serial") | {"name": "optical", "assumption": "stored"}
    missing = claim | {"after": "declining"}
    spec = {"packets": {"key": text}}
    records = {
        "key": [
            {"status": "truncated"},
            *[
                {
                    "mode": "direct",
                    "seed": i,
                    "status": "valid",
                    "pair": {"A": claim, "B": missing},
                }
                for i in [0, 1]
            ],
        ]
    }
    jobs, slots = f.generate(spec, records)
    assert len(slots) == 4 and len(jobs) == 2
    assert slots[0]["old"] and not slots[0]["calls"]
    assert slots[1]["calls"] == slots[3]["calls"] and len(slots[1]["calls"]) == 2
    for job in jobs.values():
        ((key, query),) = job["rows"]
        assert worker.digest(query) == key
        value = json.loads(query["messages"][1]["content"])
        assert value["hypothesis"] == missing and value["role"]["driver"] == "light"
    with pytest.raises(ValueError):
        f.packet(value["role"] | {"outcome": "secret"}, missing)


def test_equation_envelope_is_strict_and_inert():
    data = dict.fromkeys(f.FIELDS, "v") | {"stages": "two", "explanation": "memory"}
    base = {
        "status": "responded",
        "finish": "stop",
        "usage": {"total_tokens": 1},
        "seconds": 0.0,
    }
    for content, outcome in [
        (json.dumps(data), "proposed"),
        (json.dumps(data | {"stages": "decline"}), "declined"),
        (json.dumps(data | {"stages": 0}), "invalid"),
        (json.dumps(data | {"arbitrary": 7}), "invalid"),
        ('{"drive":"v",' + json.dumps(data)[1:], "invalid"),
    ]:
        assert f.parse(base | {"content": content})["status"] == outcome
    assert f.parse(base | {"finish": "length"})["status"] == "truncated"
    with pytest.raises(ValueError):
        f.parse({"status": "network_error"})
