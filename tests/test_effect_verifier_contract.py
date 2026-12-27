"""Prevent disputes, silence and optional hypotheses from manufacturing support."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.effect_verifier import contract, language
from tests.test_process_evidence_interpret import QUOTE, B, claim, prior

POS = "u1/y1/positive_relay"
RELAY = "u1/y1/upstream"
REQUIRE = "required"


def statement(*votes):
    ballots = []
    for seed, items in zip(language.SEEDS, votes, strict=True):
        ballots.append(
            {
                "seed": seed,
                "status": "parsed",
                "answer": {
                    "items": [
                        {"property": key, "role": v, "quote": QUOTE}
                        for key, v in items.items()
                    ],
                    "coverage": "complete",
                },
            }
        )
    return {"statement": QUOTE, "line": "L2", "aliases": B.keys, "ballots": ballots}


def test_majority_of_weak_claims_cannot_be_promoted_to_a_stronger_one():
    weak = statement({POS: REQUIRE}, *[{RELAY: REQUIRE}] * 4)
    result = contract.build(B, [weak], [])
    assert [x["kind"] for x in result["checks"]] == ["upstream"]
    assert result["coverage"]["cited_all_bullets"]
    stronger = statement(*[{POS: REQUIRE}] * 3, *[{RELAY: REQUIRE}] * 2)
    result = contract.build(B, [stronger], [])
    assert [x["kind"] for x in result["checks"]] == ["positive_relay"]
    counts = next(x for x in result["readings"] if x["kind"] == "upstream")
    assert counts["role"] == "entailed" and len(counts["votes"]["required"]) == 5


def test_unresolved_coverage_and_retained_hard_requirements():
    perm = statement(*[{POS: "optional"}] * 5)
    assert not contract.build(B, [perm], [])["coverage"]["cited_all_bullets"]
    older = prior(claim("exclusive_relay"))["claims"]
    q = statement(*[{RELAY: REQUIRE}] * 5)
    c = contract.build(B, [q], older)
    assert (
        not c["coverage"]["cited_all_bullets"] and c["checks"][-1]["retained_exclusion"]
    )
    assert c["formal"] == [["u1", "y1", "delayed_path"]]
    q = statement(*[{POS: REQUIRE}] * 2, *[{RELAY: REQUIRE}] * 3)
    assert not contract.build(B, [q], [])["coverage"]["cited_all_bullets"]
    q = statement(*[{POS: REQUIRE}] * 4, {RELAY: "forbidden"})
    assert not contract.build(B, [q], [])["coverage"]["cited_all_bullets"]
    new = replace(B, text="A. Task\n" + QUOTE + "\n- Other\nB. Data")
    with pytest.raises(ValueError, match="bullet"):
        contract.build(new, [q], [])
    assert not contract.build(replace(B, text="Missing format"), [], [])["coverage"][
        "cited_all_bullets"
    ]


def test_contradictions_and_missing_votes():
    rows = statement(
        *[{"y1/y1/weakening": "required", "y1/y1/reinforcement": "required"}] * 5
    )
    assert "opposite signs" in contract.build(B, [rows], [])["issues"][0]
    row = deepcopy(rows)
    row["ballots"][0] = row["ballots"][1]
    with pytest.raises(ValueError, match="duplicated"):
        contract.build(B, [row], [])
    row = deepcopy(rows)
    row["ballots"][0]["answer"]["items"][0]["quote"] = "made up"
    with pytest.raises(ValueError, match="Unverified"):
        contract.build(B, [row], [])
    row = deepcopy(rows)
    row["ballots"][0]["answer"]["items"].append(row["ballots"][0]["answer"]["items"][0])
    with pytest.raises(ValueError, match="Unverified"):
        contract.consensus(row)
    row = deepcopy(rows)
    row["aliases"] = {}
    with pytest.raises(ValueError, match="Changed"):
        contract.build(B, [row], [])
    for b in rows["ballots"][:3]:
        b["status"] = "unfinished"
    assert contract.consensus(rows)["issues"]


def test_partial_ballots_cannot_grant_or_block_endorsement():
    q = statement(*[{POS: REQUIRE}] * 2, *[{RELAY: REQUIRE}] * 3)
    for ballot in q["ballots"][:2]:
        ballot["answer"]["coverage"] = "incomplete"
    c = contract.build(B, [q], [])
    assert c["counts"] == {"L2": 3} and not c["issues"]
    assert [x["kind"] for x in c["checks"]] == ["upstream"]
    assert "positive_relay" not in {x["kind"] for x in c["readings"]}
