"""Check role coverage and blinded pairings, including mismatched joins."""

from copy import deepcopy

import pytest

from scripts.independent_verifier import outcomes, selection, sources
from tests.test_effect_verifier_pipeline import choice


def compare(pool, covered=True):
    return outcomes.choice(selection.recommend(pool, covered))


def test_preserve_reason_for_abstention():
    x, y = choice("x", 0.02, "conflict"), choice("y", 0.2, "unresolved")
    assert compare([], True)["status"] == "no_fit"
    assert compare([x])["status"] == "all_conflict"
    assert compare([x, y], False)["status"] == "interpretation_gap"
    p = compare([x, y])
    assert p["status"] == "provisional" and p["outside"]
    assert p["forecast"] == "x" and p["choice"] == "y"
    assert p["different_from_forecast"] and not p["endorsement_change"]
    assert p["difference"] == pytest.approx(0.18)


def test_different_scientific_ties_and_unsafe_summary():
    x, y, z = (
        choice("x", 0.02, "conflict"),
        choice("y", 0.0209, "consistent", 5),
        choice("z", 0.0215, "consistent", 2),
    )
    r = selection.recommend([x, y, z], True)
    p = outcomes.choice(r)
    assert p["status"] == "supported" and p["endorsement_change"]
    assert p["outside"] and p["forecast_supported"]
    r["scientific_first"]["tier"].remove("z")
    with pytest.raises(ValueError, match="Inconsistent"):
        outcomes.choice(r)


def test_no_missing_or_silent_behavior():
    def check(*labels):
        return outcomes.behavior(
            {
                "entries": [{"grade": k} for k in labels],
                "counts": {"checks": {k: labels.count(k) for k in set(labels)}},
            }
        )

    assert check("agrees", "agrees")["all_agree"]
    assert check()["open"] and not check()["all_agree"]
    assert check("differs")["discrepancy"]
    assert (
        check("unavailable", "fails")["open"]
        and check("unavailable", "fails")["discrepancy"]
    )
    with pytest.raises(ValueError, match="count"):
        outcomes.behavior(
            {"entries": [{"grade": "fails"}], "counts": {"checks": {"agrees": 1}}}
        )


def test_control_labels_count_withheld_outcomes_separately():
    items = [
        {"expected": "conflict", "methods": {"effects": {"status": v}}}
        for v in ["conflict", "consistent", "unresolved"]
    ]
    out = outcomes.controls_score(items)
    assert out["effects"]["tally"] == {"right": 1, "withheld": 1, "wrong": 1}
    assert out["routes"]["tally"] == {"withheld": 3}


def test_reject_mixed_slot_and_result_rosters():
    decision = selection.recommend([choice("x", 0.1, "consistent")], True)
    models = {"x": {"loss": 0.1}}
    panel = {
        "p": {
            "selection": {"effects": {"declared": decision}},
            "models": models,
            "primary": "x",
        }
    }
    old = {"p": {"models": models, "original": "x"}}
    curves = {
        "p": {
            "original": "x",
            "fits": deepcopy(models),
            "forecast": "x",
            "scientific": "x",
        }
    }
    sources.check_alignment(panel, curves, old, {"p": models}, old)
    with pytest.raises(ValueError, match="Incomplete"):
        sources.check_alignment(panel, curves, old, {}, old)
    curves["p"]["fits"]["x"]["loss"] = 0.2
    with pytest.raises(ValueError, match="mismatch"):
        sources.check_alignment(panel, curves, old, {"p": models}, old)


def test_anchored_report_input(tmp_path):
    p = tmp_path / "receipt"
    p.write_text("a")
    from hashlib import sha256

    digest = sha256(b"a").hexdigest()
    assert sources.verified(p, digest) == p
    p.write_text("b")
    with pytest.raises(ValueError, match="Unrecognized"):
        sources.verified(p, digest)


def test_label_audit_uses_identical_coverage_rules():
    q = {
        "source": "p",
        "target": "r",
        "kind": "path",
        "role": "required",
        "status": "consistent",
    }
    item = {"grade": "supported", "checks": [q], "covered": False}
    for view in ("declared", "complete"):
        grades = outcomes.reading_grades(item, item, False)
        expected = "supported" if view == "declared" else "interpretation_gap"
        assert grades["qwen_" + view] == grades["independent_" + view] == expected
    empty = item | {"checks": [q | {"kind": "formal_paths"}]}
    assert set(outcomes.reading_grades(empty, empty, False).values()) == {
        "interpretation_gap"
    }
    assert outcomes.common_checks(item, item) == {"consistent / consistent": 1}
    assert not outcomes.common_checks(
        item, item | {"checks": [q | {"role": "forbidden"}]}
    )
