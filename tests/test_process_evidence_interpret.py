"""The distinction between a specified effect and one particular wiring."""

from dataclasses import replace

import pytest

from scripts.hypothesis_selection.readings import SEEDS
from scripts.process_evidence import interpret
from tests.test_feedback_paths_campaign import brief

QUOTE = "- latent instrument"
B = replace(brief(), text="A. Task\n" + QUOTE + "\nB. Other")


def claim(k, s="u1"):
    return {
        "source": s,
        "target": "y1",
        "kind": k,
        "seeds": list(SEEDS),
        "spans": ["instrument"] * 3,
    }


def record(*claims):
    return {"L2": {"quote": QUOTE, "claims": list(claims), "missing": []}}


def prior(*claims):
    return {
        "claims": [c | {"quote": QUOTE, "citation": "L2"} for c in claims],
        "missing": [],
        "uncovered": {},
    }


def test_cannot_erase_prior_direction_or_exclusion_from_the_strict_record():
    x = record(
        claim("opposition"),
        claim("driver_unspecified_opposition"),
        claim("accumulation", "y1"),
    )
    old = claim("negative_relay")
    z = interpret.bind(B, prior(old), x)
    assert z["assumptions"] == z["prior"]
    assert len(z["process"]) == 2 and len(z["strict"]) == 3
    assert z["triggers"] == ["accumulation"] and not interpret.needs(z)
    assert len(interpret.needs(z, "strict")) == 1
    z = interpret.bind(B, prior(old, claim("exclusive_relay")), x)
    assert not z["assumptions"] and z["process"] == z["strict"]
    with pytest.raises(ValueError, match="majority"):
        x["L2"]["claims"].append(claim("upstream"))
        interpret.bind(B, prior(), x)


def test_new_claim_is_required_and_weak_votes_cannot_fill_coverage():
    assert not interpret.bind(B, prior(), record())["coverage"]["cited_all_bullets"]
    item = claim("shared_loss", "y1")
    z = interpret.bind(B, prior(), record(item))
    assert z["coverage"]["cited_all_bullets"] and z["additional"] == z["process"]
    assert z["process"] == z["strict"]
    for update in (
        {"seeds": [SEEDS[0]] * 3},
        {"spans": ["other"] * 3},
        {"source": "u1"},
    ):
        with pytest.raises(ValueError, match="vote"):
            interpret.bind(B, prior(), record(item | update))
    with pytest.raises(ValueError, match="roster"):
        interpret.bind(B, prior(), {})
