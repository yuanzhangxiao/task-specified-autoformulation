"""Removing metadata must not change the mathematical verdict."""

import pytest

from scripts.hypothesis_expansion import catalog, relabel
from scripts.latent_predictions import signatures


def test_renaming_leaves_equations_unchanged_without_blinding_properties():
    claim = signatures.signature("single") | {
        "name": "Photodiode",
        "assumption": "proportional",
    }
    slot = {
        "role": "optical",
        "claim": claim,
        "calls": {},
        "old": signatures.compatible(claim),
    }
    plan = {"mapping": {"experimental": "optical"}, "slots": [slot]}
    db = catalog.analyze(plan, {})
    blind, roles, keys = relabel.substitute(db, plan, {})
    assert blind["mapping"] == {keys["experimental"]: roles["optical"]}
    assert blind["slots"][0]["claim"] == signatures.signature("single")
    db["library"] = {}
    with pytest.raises(ValueError, match="metadata"):
        relabel.substitute(db, plan, {})


def test_anonymous_pair_keeps_missing_second_and_skips_prior():
    trial = {
        "role": "p",
        "arm": "independent",
        "seed": 7,
        "mode": "plain",
        "pair": {"A": signatures.signature("single") | {"name": "unused"}},
    }
    data = [trial | {"prior": k} for k in (False, True)]
    assert [z["pair"] for z in relabel.blinded(data, {"p": "new"})] == [
        {"A": signatures.signature("single")}
    ]
