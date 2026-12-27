"""A binding prohibition survives even when a proposed implementation does not."""

from dataclasses import asdict, replace

import pytest

from scripts.mechanism_scope import compiler as sc
from scripts.mechanism_scope import questions as q
from scripts.mechanism_scope import reading
from scripts.process_evidence import interpret
from tests.test_mechanism_scope_questions import answer, votes
from tests.test_process_evidence_interpret import QUOTE, B, claim, prior, record


def bind(*kinds):
    return interpret.bind(
        B, prior(*(claim(k, "y1" if k in q.LOCAL else "u1") for k in kinds)), record()
    )


def read(bound, labels):
    catalog = reading.nominations(B, bound["strict"])
    return {
        sc.identity(line, probe): {
            "votes": [],
            "status": labels.get(probe.kind, "unstated"),
        }
        for line, ps in catalog.items()
        for probe in ps
    }


def test_required_weaker_route_and_optional_scientific_claim():
    bound = bind("positive_relay", "shared_loss")
    grid = read(bound, {"upstream": "required"})
    out = sc.resolve(B, bound, grid)
    assert [x["kind"] for x in out["checks"]] == ["hidden_relay"]
    assert out["coverage"]["cited_all_bullets"]
    assert out["formal"] == [["u1", "y1", "delayed_path"]]
    assert len([c for c in out["clauses"] if c["role"] == "optional"]) == 3
    new = sc.resolve(
        B, bound, read(bound, {"positive_relay": "required", "upstream": "required"})
    )
    assert [x["kind"] for x in new["checks"]] == ["positive_relay"]
    assert [x["kind"] for x in new["clauses"] if x["role"] == "entailed"] == [
        "hidden_relay",
        "positive_path",
    ]
    with pytest.raises(ValueError, match="Incomplete"):
        sc.resolve(B, bound, {})


def test_protect_explicit_exclusivity_and_reject_logical_conflict():
    z = bind("exclusive_relay")
    out = sc.resolve(B, z, read(z, {}))
    assert out["checks"][0]["kind"] == "exclusive_relay"
    assert not out["coverage"]["cited_all_bullets"]
    out = sc.resolve(
        B, z, read(z, {"exclusive_relay": "required", "upstream": "forbidden"})
    )
    assert not out["coverage"]["cited_all_bullets"]
    assert any(row[0] == "contradictory readings" for row in out["issues"])
    out = sc.resolve(
        B, z, read(z, {"exclusive_relay": "required", "upstream": "required"})
    )
    assert out["coverage"]["cited_all_bullets"]


def test_no_automatic_pass_on_silence_missing_citations_or_disagreement():
    z = bind("negative_loop")
    out = sc.resolve(B, z, read(z, {}))
    assert not out["coverage"]["cited_all_bullets"] and not out["checks"]
    out = sc.resolve(
        B, z, read(z, {"return_loop": "required", "negative_loop": "unclear"})
    )
    assert not out["coverage"]["cited_all_bullets"] and out["checks"]
    out = sc.resolve(
        B, z, read(z, {"return_loop": "required", "inhibitory_return": "required"})
    )
    assert out["coverage"]["cited_all_bullets"]
    assert out["checks"][0]["kind"] == "inhibitory_return"
    z["strict"].append(
        claim("increases_rate") | {"citation": "L4", "quote": "- motor speed"}
    )
    b = replace(B, text=B.text + "\n- motor speed")
    out = sc.resolve(b, z, read(z, {"inhibitory_return": "required"}))
    assert [c["role"] for c in out["clauses"] if c["citation"] == "L4"] == ["optional"]
    assert out["coverage"]["cited_all_bullets"]


def test_shadow_readings_cannot_override_registered_nominations():
    z = bind("shared_loss")
    rs = []
    a = answer("no", evidence=QUOTE)
    for item in reading.scientific("q", B, z["strict"]):
        ballots = votes(a, a, a)
        rs.append(
            asdict(item) | q.consensus(item.statement, ballots) | {"ballots": ballots}
        )
    book = {"rows": [{"panel": "blind"}, *rs]}

    def run():
        return sc.compile_all({"q": B}, {"q": z}, book)["q"]

    out = run()
    assert len(out["checks"]) == 1 and len(out["audit_only"]) > 1
    rs[0]["status"] = "forbidden"
    with pytest.raises(ValueError, match="disagrees"):
        run()
    rs[0]["citation"] = "L4"
    with pytest.raises(ValueError, match="Different"):
        run()
