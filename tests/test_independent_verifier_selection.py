"""Contrasts where prediction, scientific support and provisional rank disagree."""

from dataclasses import replace
from itertools import product

import pytest

from scripts.effect_verifier import pipeline
from scripts.independent_verifier import requirements, selection
from tests.test_effect_verifier_pipeline import choice
from tests.test_process_evidence_interpret import B


def contract(b=B, coverage="complete", role="required"):
    return {
        "prompt_sha256": requirements.prompt_hash(b),
        "formal": b.task.model_dump(mode="json"),
        "aliases": b.keys,
        "bullets": {
            "L2": {
                "source_line": "- latent instrument",
                "statement": "latent instrument",
                "unencoded": [],
                "answer": {
                    "items": [
                        {
                            "property": "u1/y1/upstream",
                            "role": role,
                            "quote": "instrument",
                        }
                    ],
                    "coverage": coverage,
                },
            }
        },
        "coverage": coverage,
    }


def test_preserve_gaps_and_optional_roles():
    code = requirements.compile_scope(B, contract(coverage="incomplete"))
    assert not pipeline.bind(code, B)[2] and len(code["checks"]) == 1
    opt = requirements.compile_scope(B, contract(role="optional"))
    assert not opt["checks"] and len(pipeline.bind(opt, B)[1]) == 1
    assert pipeline.bind(requirements.compile_scope(B, contract()), B)[2]


@pytest.mark.parametrize(
    "field,value",
    [("property", "u4/y1/path"), ("role", "truth"), ("quote", "fabricated")],
)
def test_refuse_unbound_atom_or_claim(field, value):
    obj = contract()
    obj["bullets"]["L2"]["answer"]["items"][0][field] = value
    with pytest.raises(ValueError):
        requirements.compile_scope(B, obj)


def test_different_text_contradiction_or_unencoded_bullet():
    obj = contract()
    with pytest.raises(ValueError):
        requirements.compile_scope(replace(B, text=B.text + " edited"), obj)
    obj["bullets"]["L2"]["unencoded"] = ["Which pool?"]
    with pytest.raises(ValueError, match="coverage"):
        requirements.compile_scope(B, obj)
    obj["bullets"]["L2"]["unencoded"] = []
    obj["bullets"]["L2"]["answer"]["items"].append(
        {"property": "u1/y1/path", "role": "forbidden", "quote": "instrument"}
    )
    with pytest.raises(ValueError, match="modalities"):
        requirements.compile_scope(B, obj)


def test_no_implicit_support_for_partial_findings():
    x = choice("x", 0.020, "conflict")
    y = choice("y", 0.400, "unresolved")
    res = selection.recommend([x, y], True)
    assert res["primary"]["key"] == "x" and res["scientific"] is None
    assert res["scientific_first"]["status"] == "provisional"
    assert res["scientific_first"]["choice"]["key"] == "y"
    assert not res["scientific_first"]["choice"]["supported"]
    assert selection.recommend([x, y], False)["scientific_first"]["choice"] is None
    assert (
        selection.recommend([x], True)["scientific_first"]["status"] == "all_conflict"
    )
    assert selection.recommend([], True)["scientific_first"]["status"] == "no_fit"


def test_bands_can_change_the_identity_of_a_supported_model():
    pool = [
        choice("x", 0.02, "conflict"),
        choice("y", 0.0209, "consistent", 6),
        choice("z", 0.0215, "consistent", 3),
    ]
    p = selection.recommend(pool, True)
    assert p["scientific"]["key"] == "y"
    assert p["scientific_first"]["choice"]["key"] == "z"


def test_existence_theorem_and_pool_order_under_all_trinary_grades():
    for states in product(("consistent", "unresolved", "conflict"), repeat=4):
        pool = [
            choice(f"s{i}", loss, q, 4 - i)
            for i, (loss, q) in enumerate(
                zip([0.0, 0.00008, 0.00017, 0.4], states, strict=True)
            )
        ]
        for coverage in (True, False):
            a = selection.recommend(pool, coverage)
            b = selection.recommend(pool[::-1], coverage)
            assert bool(a["scientific"]) == (coverage and "consistent" in states)
            for key in ("primary", "scientific", "scientific_first"):
                assert a[key] == b[key]
