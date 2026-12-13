"""A public obligation must be distinguishable from a modeling decision."""

from copy import deepcopy

import pytest

from scripts import audit_sequential_contracts as audit

TEXT = """The primary objective is to recover the following task-required mechanism:
- a delayed regulator-dependent removal pathway associated with rate(t).

Target channels:
- level(t): primary stored quantity
- rate(t): regulatory quantity
Supplied auxiliaries:
- constant(t): baseline-removal-like rate
Declared external inputs:
- a(t): forcing rate
Use these supplied inputs in continuous-time equations.
Every modeled state has a causal initialization from available information.
"""
ROWS = [
    {
        "trajectory_id": "train_0",
        "time": [0, 1],
        "targets": {"level": [10, 9], "rate": [2, 3]},
        "inputs": {"a": [0, 1]},
        "auxiliaries": {"constant": [2, 2]},
        "covariates": {},
    }
]
RAW = {
    "inputs": {"a": "unclear"},
    "initialization": "observed",
    "m1": {
        "kind": "delayed_path",
        "driver": "rate",
        "endpoint": "latent",
        "stock": "none",
        "baseline": "none",
    },
}


def test_coexistence_and_provenance():
    raw = deepcopy(RAW)
    result = audit.replay(TEXT, ROWS, {"reply": raw, "inventory_errors": []})
    assert raw == RAW
    assert result["evidence"]["training_targets_with_t0"] == ["level", "rate"]
    assert result["evidence"]["common_hidden_preparation"] is None
    assert result["evidence"]["held_out_restriction"] is None
    stage = result["policy"]
    assert stage["status"] == "unresolved"
    assert stage["reply"]["inputs"] == {"a": "required"}
    assert stage["reply"]["initialization"] == "causal"
    assert stage["reply"]["m1"] == RAW["m1"]
    assert len(result["specializations"]) == 1
    compiled = result["hybrid"]
    assert compiled["status"] == "executable"
    assert compiled["contract"]["removal"]["baseline"] == "constant"
    assert "rate" in compiled["inferred_nonnegative"]
    assert all(path["source"] != "a" for path in compiled["contract"]["required_paths"])


def test_explicit_shared_preparation_and_time_zero_are_compatible():
    extra = "Unobserved initial quantities are shared across runs."
    facts = audit.evidence(TEXT + extra, ROWS)
    assert facts["common_hidden_preparation"]
    assert audit.policy(TEXT, ROWS, RAW, facts)[0]["initialization"] == "observed"
    no_start = deepcopy(ROWS)
    no_start[0]["time"] = [1, 2]
    assert not audit.evidence(TEXT, no_start)["training_targets_with_t0"]
    with pytest.raises(ValueError, match="training"):
        audit.evidence(TEXT, [ROWS[0] | {"trajectory_id": "val_0"}])


@pytest.mark.parametrize(
    "exception",
    ["Except for input a(t).", "Do not use a(t).", "Use future observations."],
)
def test_contradictions_remain_unresolved(exception):
    result = audit.replay(
        TEXT + exception, ROWS, {"reply": RAW, "inventory_errors": []}
    )
    assert "abstention" in result and "hybrid" not in result


def test_no_specialization_with_incompatible_driver_or_extra_claim():
    rule = audit.role_constraints.bind(TEXT, ROWS)
    for change in [
        {"endpoint": "level"},
        {"baseline": "other"},
        {"driver": "level"},
        {"kind": "path"},
    ]:
        original = RAW | {"m1": RAW["m1"] | change}
        assert audit.refine(original, rule) == (original, [])
    assert audit.refine(RAW, {}) == (RAW, [])
    assert audit.replay(TEXT, ROWS, {"reply": RAW, "inventory_errors": ["a"]})[
        "abstention"
    ]
    different = RAW | {
        "m1": {"kind": "isolated_storage", "stock": "level", "endpoint": "rate"}
    }
    with pytest.raises(ValueError, match="conflicts"):
        audit.policy(TEXT, ROWS, different, audit.evidence(TEXT, ROWS))


def test_storage_duplicate_needs_actual_equivalence(monkeypatch):
    same = RAW | {
        "m1": {"kind": "isolated_storage", "stock": "level", "endpoint": "level"}
    }
    monkeypatch.setattr(
        audit,
        "_compile",
        lambda t, r, a: {"status": "executable", "value": a["m1"]["stock"]},
    )
    with pytest.raises(ValueError, match="immaterial"):
        audit.policy(TEXT, ROWS, same, audit.evidence(TEXT, ROWS))
