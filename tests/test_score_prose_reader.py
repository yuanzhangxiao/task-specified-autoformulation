"""Scoring must be insensitive to order, while counting missing or extra roles."""

import pytest

from scripts import score_prose_reader as study

ANSWER = {
    "inputs": {"a": "required", "b": "required"},
    "initialization": "causal",
    "m1": {"kind": "path", "driver": "a", "endpoint": "x"},
    "m2": {
        "kind": "delayed_removal",
        "driver": "y",
        "endpoint": "latent",
        "baseline": "j",
        "stock": "x",
    },
}


def test_legacy_score_and_role_precision():
    swapped = ANSWER | {"m1": ANSWER["m2"], "m2": ANSWER["m1"]}
    assert study.comparison(swapped, ANSWER)["exact"]
    extra = study.comparison(ANSWER | {"m3": ANSWER["m1"]}, ANSWER)
    assert not extra["exact"] and extra["correct"] == 2 and extra["returned"] == 3
    missing = study.comparison({}, ANSWER)
    assert not missing["exact"] and missing["correct"] == 0
    altered = ANSWER | {"m2": ANSWER["m2"] | {"baseline": "none"}}
    changed = study.comparison(altered, ANSWER)
    assert not changed["exact"] and changed["without_baseline"]
    with pytest.raises(ValueError, match="Missing review"):
        study.comparison(ANSWER, {})


def test_preview_counts_only_preflighted_models(monkeypatch):
    item = {"spec": {"graph": {"a": "b"}}, "preflight": {"reasons": []}}

    def fake(contract, rows, limit):
        assert limit == 24 and rows == ["train"]
        return {"shortlist": [item]}

    monkeypatch.setattr(study.common_construction, "generate", fake)
    assert len(study._preview({}, ["train"])["shortlist"]) == 1
    item["preflight"]["reasons"].append("failed")
    with pytest.raises(ValueError, match="preflight"):
        study._preview({}, ["train"])


def test_extended_evaluation_is_separate():
    text = (
        "a causal initialization from available information\n"
        "- x(t): primary nonnegative target"
    )
    raw = {
        "nonnegative": {"x": {"value": "unspecified"}},
        "initial_reading": {"value": "unspecified"},
        "causal_initialization": {"value": "explicit"},
        "hidden_preparation": {"value": "unspecified"},
    }
    result = study._additional(text, ANSWER, raw, ["x", "missing"])
    assert not result.pop("nonnegative.missing")
    assert not result.pop("nonnegative.x")
    assert all(result.values())
    assert study.comparison(ANSWER, ANSWER)["exact"]


@pytest.mark.parametrize("endpoint", ["latent", "rate"])
def test_missing_or_indirect_rate(endpoint):
    source = {"x": ["aux"], "aux": ["x"], "rate": ["y"], "y": []}
    spec = {"graph": {"sources": source}}
    contract = {"removal": {"name": "rate"}}
    relations = [ANSWER["m2"] | {"endpoint": endpoint}]
    assert not study._stock_paths(spec, contract, relations)
    source["aux"].append("rate")
    assert study._stock_paths(spec, contract, relations)
