"""The hypothetical hard constraint must never be a hidden forecast rule."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.effect_verifier import comparison, library, pipeline, study
from scripts.formal_evaluation import identity as ids
from tests.test_effect_verifier_checks import mod
from tests.test_effect_verifier_pipeline import choice, scope
from tests.test_process_evidence_interpret import B


def test_strict_no_conflict_leaves_a_partially_verified_model_unendorsed():
    x = choice("x", 1e-6, "conflict")
    z = choice("z", 0.004, "unresolved")
    maybe = choice("maybe", 1e-5, "unresolved")
    maybe = replace(maybe, findings=maybe.findings * 2)
    result = comparison.no_conflict([x, z, maybe], True)
    assert result["min_unresolved"] == 1 and result["feasible"] == 2
    assert result["tier"] == ["z"] and result["choice"]["key"] == "z"
    assert not result["choice"]["supported"]
    y = choice("y", 0.3, "consistent")
    assert comparison.no_conflict([x, z, y], True)["choice"]["supported"]
    assert comparison.no_conflict([x, z, y], False)["choice"] is None
    assert comparison.no_conflict([x], True)["choice"] is None


def test_mask_every_word_and_keep_the_same_effect_decision():
    r = scope(**{"u1/y1/path": "required", "u1/y1/opposition": "optional"})
    hidden = comparison._strip(r)
    assert "instrument" not in str(hidden)
    assert not hidden["issues"]

    def assess(s):
        return comparison.evaluate(
            B, {"main": s, "reverse": s}, mod(), "test", 0.001, (1,)
        )

    results = assess(hidden)
    assert results == assess(r)
    candidate, optional = results["effects"]
    assert optional[0]["kind"] == "opposition"
    assert all(g["kind"] != "opposition" for g in candidate.findings)
    assert library.witness(mod()) == library.witness(mod())
    assert library.witness(mod()) != library.witness(mod(via="positive"))


def test_archive_joins_cannot_promote_a_partial_fit_or_swap_sources():
    x = choice("x", 0.01, "conflict")
    z = choice("z", 0.02, "unresolved")
    normal = pipeline.select([x, z], True)
    comparison._require_unchanged(normal, normal)
    for changes in (
        {"qualified": []},
        {"reference": normal["reference"] | {"loss": 0}},
        {"primary": normal["primary"] | {"key": "z"}},
    ):
        with pytest.raises(ValueError):
            comparison._require_unchanged(normal, normal | changes)
    obj = {
        "key": "a",
        "models": {},
        "groups": {"combined": normal},
        ids.DIGEST: "first",
    }
    prev = deepcopy(obj)
    prev["previous"] = "not_the_same"
    with pytest.raises(ValueError):
        comparison.old_decisions(obj, {"other": prev})


def test_check_numerical_replay_against_decisions(tmp_path):
    task = {"models": {"f": {"witness": "abc"}}}
    receipt = {"ticket": {"original": "fitted"}, "study": task}
    ids.write(tmp_path / "assessment" / "k" / "assessment.json", receipt)
    context = ids.content_hash(library.method())
    root = tmp_path / "neutral"
    ticket = {"method": context, "key": "k", "slot": "f", "fit": "fitted"}
    record = {
        "ticket": ticket,
        "computed": {"inherited": False, "witness": "abc", "ports": 3, "starts": 1},
    }
    path = root / "checks" / (ids.content_hash(ticket) + ".json")
    pin = ids.write(path, record)[ids.DIGEST]
    index = ids.write(
        root / "manifest.json", {"method": context, "tasks": {"k": {"f": pin}}}
    )[ids.DIGEST]
    assert study.validate_witnesses(root, {"k": task}, index)["ports"] == 3
    changed = deepcopy(task)
    changed["models"]["f"]["witness"] = "def"
    with pytest.raises(ValueError):
        study.validate_witnesses(root, {"k": changed}, index)
    with pytest.raises(ValueError):
        study.validate_witnesses(root, {}, index)
