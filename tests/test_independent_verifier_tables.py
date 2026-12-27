"""Verify denominators, modality reporting and safe text delivery."""

import csv
import io

import pytest

from scripts.independent_verifier import tables


def test_csv_does_not_reinterpret_strings():
    result = tables.csv_text(
        [{"atom": "  =2+2", "value": -0.5}, {"atom": "difference", "more": "a,b"}]
    )
    got = list(csv.DictReader(io.StringIO(result)))
    assert got[0]["atom"] == "'  =2+2" and got[0]["value"] == "-0.5"
    assert got[1]["more"] == "a,b"
    with pytest.raises(ValueError, match="Missing"):
        tables.csv_text([])


def test_contract_tallies_are_not_model_counts():
    a = {
        "coverage": "incomplete",
        "bullets": {
            "L9": {
                "answer": {"items": [{"role": "forbidden"}, {"role": "optional"}]},
                "basis": {"a": {"mapping": "exact"}, "b": {"mapping": "partial"}},
            }
        },
    }
    b = {
        "coverage": "incomplete",
        "bullets": {"L2": {"answer": {"items": []}, "basis": {}}},
    }
    r = tables.mapping({"a": a, "b": b})
    assert r["programs"] == r["bullets"] == 2
    assert r["expressed"] == 1
    assert r["properties"] == {"forbidden": 1, "optional": 1}
    assert r["match"] == {"exact": 1, "partial": 1}


def test_evidence_pairing_cannot_switch_actor():
    a = {
        "source": "u1",
        "target": "y2",
        "role": "required",
        "status": "unresolved",
        "kind": "path",
    }
    cases = {m: {"checks": [a.copy()]} for m in ["effects", "routes", "analytic"]}
    catalog = {"i": {"models": {"X": {"cases": cases}}}}
    assert next(tables.clauses("fixture", catalog))["target"] == "y2"
    cases["routes"]["checks"][0]["target"] = "y1"
    with pytest.raises(ValueError, match="Changed"):
        list(tables.clauses("fixture", catalog))
