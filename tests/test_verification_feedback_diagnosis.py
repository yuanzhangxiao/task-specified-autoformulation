"""An existing alternative cannot count as repaired and a failure still costs work."""

import pytest

from scripts.verification_feedback import diagnosis as d
from tests.test_verification_feedback_choices import row, trial


def fit(loss, status="consistent", preserved=True):
    v = trial(loss, status, preserved)
    v["option"] = {"key": "abc", "source": "local"}
    v["change"].update(passed=[1], softened=[])
    return v


def test_new_minimum_can_drop_a_protected_child_and_support_is_not_a_pool_vote():
    p = row(0.2, "unresolved")
    r = {"a": fit(0.19), "b": fit(0.15, "unresolved"), "c": fit(0.04, preserved=False)}
    pool = {"p": p}
    result = d.summarize(p, pool, r)
    assert result["passes"] == 1 and result["competitive"] and result["fixed_band"]
    assert not result["updated_band"]
    assert result["best_slot"] == "a" and result["best_first"] == 0.19
    pool["sibling"] = row(0.08, "consistent")
    report = d.summarize(p, pool, r)
    assert report["competitive"] and not report["fixed_band"]
    only = d.summarize(p, pool, {"b": r["b"]})
    assert not only["pass"] and not only["competitive"] and only["best_slot"] is None


def test_overlap_preserves_charge_multiplicity_and_distinguishes_recipe():
    base = {"a": fit(1) | {"stamp": "s1"}, "b": fit(1) | {"stamp": "s2"}}
    changed = {"a": fit(1) | {"stamp": "s1"}, "b": fit(1) | {"stamp": "s3"}}
    assert d.overlap(base, base)["common_starts"] == 2
    assert d.overlap(base, changed)["graphs_common"] == 1
    assert d.overlap(base, changed)["common_starts"] == 1


def test_do_not_ignore_regressed_measurements_with_unchanged_verdict():
    p = row(0.1, "unresolved")
    a = p["checks"][0]
    a.update(kind="opposing_recovery", evidence={"expected": [1, -1], "fitted": [1, 0]})
    other = fit(0.1, "unresolved")
    other["assessment"]["checks"][0].update(
        kind="opposing_recovery", evidence={"expected": [1, -1], "fitted": [0, -1]}
    )
    (change,) = d.finding_changes(p, {"a": other})
    assert change["lost_returns"] == 1 and change["added_returns"] == 1
    other["assessment"]["checks"][0]["source"] = "another"
    with pytest.raises(ValueError, match="obligation"):
        d.finding_changes(p, {"a": other})
