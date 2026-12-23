"""Lock all stress controls together and report no posterior probabilities."""

import pytest

from scripts.ordered_assessment import challenge, exchange, storage
from tests.test_ordered_assessment_transfer import KEY, packet


def test_exchange_locked_comparison(tmp_path):
    digest = storage.export(tmp_path / "public" / (KEY + ".json"), packet())
    manifest = storage.export(tmp_path / "manifest.json", {KEY: digest})
    protocol = storage.export(
        tmp_path / "protocol.json",
        {"version": "orion-exchange-1", "manifest": manifest, "count": 1},
    )
    opts = {
        "folder": tmp_path,
        "root": tmp_path / "study",
        "protocol": protocol,
        "manifest": manifest,
        "workers": 1,
    }
    tag = challenge.run("issue", **opts)["issued"]
    with pytest.raises(ValueError):
        challenge.run("assess", **opts)
    result = challenge.run("assess", **opts, issued=tag)
    assert challenge.run("assess", **opts, issued=tag) == result
    methods = storage.read(opts["root"] / "submission.json", result["submission"])[
        "methods"
    ]
    assert set(methods) == {"diagonal", "separate", "permutation", "point"}
    assert all(m[KEY]["prob"] is None for m in methods.values())
    assert methods["permutation"][KEY]["keep"] == ["N", "C", "H"]


def test_never_use_challenge_responses_during_issuance():
    cfg = exchange.settings()
    p = packet()
    a = challenge.evaluate(p, cfg, None)
    p["b"]["y"] = None
    assert challenge.evaluate(p, cfg, None) == a
    with pytest.raises(ValueError, match="Changed A"):
        challenge.evaluate(p, cfg, {})
    with pytest.raises(ValueError):
        challenge.answers({KEY: {"permutation": 3}}, cfg)
