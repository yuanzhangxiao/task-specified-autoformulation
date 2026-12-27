"""Paired slot accounting and decisions with full and incomplete readings."""

from dataclasses import replace

import pytest

from scripts.joint_construction import decide
from scripts.mechanism_scope import ablation, comparison
from tests.test_process_evidence_selection import assessment, slots


def slate():
    fits = slots()
    for row in fits.values():
        row["option"].update(key="candidate")
    return fits


def trigger(kind):
    return {
        "citation": "L3",
        "kind": kind,
        "source": "y1",
        "target": "y1",
        "role": "required",
    }


def test_slot_matching_handles_shared_provenance_and_ignored_nomination():
    rows = slate()
    m = {
        "candidate": [
            ["L3", "y1", "y1", "shared_loss"],
            ["L3", "y1", "y1", "accumulation"],
        ]
    }
    for k in ("shared_loss", "accumulation"):
        a, mapping = ablation.slots(rows, {"checks": [trigger(k)]}, m, True)
        assert a["combined"] == a["required_only"]
        assert len(mapping) == 2
        e, _ = ablation.slots(
            rows, {"checks": [trigger(k) | {"role": "forbidden"}]}, m, True
        )
        assert e["control"] == e["required_only"]
    b, _ = ablation.slots(rows, {"checks": []}, m, True)
    assert b["required_only"] == b["control"]
    with pytest.raises(ValueError, match="Unattributed"):
        ablation.slots(rows, {"checks": []}, {"candidate": []}, True)
    for name, row in rows.items():
        if name.startswith("refit"):
            row["option"]["start"] = 9
    with pytest.raises(ValueError, match="Unmatched"):
        ablation.slots(rows, {"checks": []}, m, True)


def test_comparison_preserves_reference_and_requires_complete_coverage():
    a = assessment("a", 0.10, False)["process"]
    b = assessment("b", 0.103, True)["process"]
    c = assessment("c", 0.14, True)["process"]
    models = {r.key: r for r in (a, b, c)}
    by_arm = {"control": ["c"], "combined": ["b"], "required_only": ["c"]}
    history = {
        "models": models,
        "groups": {
            "recheck": {"qualified": ["a"]},
            "control": decide.select([a, c], True),
            "combined": decide.select([a, b], True),
        },
    }
    result = comparison.choose(history, models, by_arm, True)
    assert result["control"]["primary"]["key"] == "a"
    assert result["control"]["scientific"]["key"] == "c"
    assert result["combined"]["primary"]["key"] == "b"
    result = comparison.choose(history, models, by_arm, False)
    assert all(
        g["primary"]["key"] == "a"
        and not g["primary"]["supported"]
        and not g["supported"]
        and g["scientific"] is None
        for g in result.values()
    )
    with pytest.raises(ValueError, match="Changed"):
        comparison.choose(history, models | {"b": replace(b, loss=1)}, by_arm, True)
    with pytest.raises(ValueError, match="lost"):
        comparison.choose(history, {"b": b, "c": c}, by_arm, True)
