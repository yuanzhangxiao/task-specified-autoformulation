"""An extra balance comparison is conditional on observable claims alone."""

import json

import pytest

from scripts.hypothesis_expansion import loss_requests as r
from scripts.latent_predictions import first, signatures


def test_hidden_balance_requests_deduplicate_and_select_by_properties():
    public = first.packet(
        {
            "driver": "power",
            "recipient": "light",
            "recipient_quantity": "level",
            "coefficient_of_h": 1,
            "background": "An unfamiliar apparatus.",
        }
    )
    claim = signatures.signature("serial") | {"name": "medium", "assumption": "storage"}
    missing = claim | {"after": "declining"}
    spec = {"packets": {"x": public}}
    rows, jobs = r.generate(
        spec,
        [
            {"role": "x", "claim": item}
            for item in [claim, missing, missing, missing | {"onset": "jump"}]
        ],
    )
    assert [v["slot"] for v in rows] == [1, 2]
    assert rows[0]["calls"] == rows[1]["calls"]
    a, b = [v for _, v in jobs["nonlinear-0"]["rows"]]
    assert a["messages"][0]["content"] + r.GUIDE == b["messages"][0]["content"]
    assert a["messages"][1] == b["messages"][1]
    assert a["seed"] == b["seed"] and a["max_tokens"] == b["max_tokens"] == 4096
    assert json.loads(a["messages"][1]["content"])["hypothesis"] == missing


def test_balance_response_is_strict_and_has_no_implicit_defaults():
    payload = {
        "choice": "propose",
        "drive": "v",
        "loss": "v**3",
        "readout": "v**3",
        "explanation": "simple",
    }
    rec = {
        "status": "responded",
        "finish": "stop",
        "seconds": 1,
        "usage": {"total_tokens": 42},
        "content": json.dumps(payload),
    }
    assert r.parse(rec)["status"] == "proposed"
    assert (
        r.parse(rec | {"content": json.dumps(payload | {"extra": 1})})["status"]
        == "invalid"
    )
    assert r.parse(rec | {"content": None})["status"] == "invalid"
    assert r.parse(rec | {"finish": "length"})["status"] == "truncated"
    with pytest.raises(ValueError):
        r.parse(rec | {"status": "failed"})
