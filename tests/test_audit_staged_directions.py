"""Direction evidence and magnitude checks on originally fitted training vectors."""

from copy import deepcopy

import pytest

from scripts import audit_staged_directions as audit


def direct():
    form = {"equations": {"y": "a*u"}, "initializers": {}, "parameters": {"a": 1.0}}
    entry = {
        "id": "toy",
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["u"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": form,
        "fit": {
            "parameters": {"a": 2.0},
            "scales": {"y": 1.0},
            "constrained_targets": ["y"],
            "training_nmse": 0.0,
            "per_target_nmse": {"y": 0.0},
        },
    }
    event = {
        "trajectory_id": "train_000",
        "time": [0.0, 1.0, 2.0],
        "inputs": {"u": [0.0, 1.0, 0.0]},
        "targets": {"y": [10.0, 11.0, 12.0]},
        "covariates": {},
        "auxiliaries": {},
    }
    return entry, event


def test_paired_replay_uses_same_initial_state_and_no_target_history():
    entry, event = direct()
    rule = {"source": "u", "target": "y"}
    original = audit.verified_rollout(entry, [event], curves=True)["curves"]
    result = audit.meal_effects(entry, [event], original, rule)["train_000"]
    assert result["status"] == "scored" and result["dose_g"] == 1.0
    assert result["terminal_delta"] == pytest.approx(2.0)
    assert result["counterfactual_domain_passed"]
    altered = deepcopy(event)
    altered["targets"]["y"][1:] = [-20.0, 100.0]
    assert audit.meal_effects(entry, [altered], original, rule)["train_000"] == result
    with pytest.raises(ValueError, match="train"):
        audit.meal_effects(
            entry, [event | {"trajectory_id": "val_000"}], original, rule
        )
    with pytest.raises(ValueError, match="did not reproduce"):
        audit.verified_rollout(entry, [altered])


def test_inactive_or_nonzero_initial_input_is_not_a_same_initial_information_probe():
    entry, event = direct()
    new_event = event | {"inputs": {"u": [1.0, 0.0, 0.0]}}
    assert not audit.meal_effects(
        entry, [new_event], [], {"source": "u", "target": "y"}
    )
    assert not audit.meal_effects(
        entry,
        [event | {"inputs": {"u": [0.0, 0.0, 0.0]}}],
        [],
        {"source": "u", "target": "y"},
    )


def test_eligibility_counts_include_missing_vectors_and_prior_conflicts():
    base = {
        "id": "good",
        "graph_sha256": "graph",
        "prefit_status": "eligible",
        "status": "fitted",
        "training_nmse": 0.5,
        "directions": {"status": "pass"},
        "structurally_eligible": True,
        "eligible_and_signed": True,
    }
    excluded = base | {
        "id": "previous_conflict",
        "prefit_status": "pointwise_conflict",
        "training_nmse": 0.05,
        "structurally_eligible": False,
        "eligible_and_signed": False,
    }
    missing = {
        "id": "missing",
        "status": "fit_failed",
        "graph_sha256": "other",
        "prefit_status": "eligible",
    }
    result = audit.summarize([missing, excluded, base], 0.1)
    assert (result["slots"], result["fitted"], result["structurally_eligible"]) == (
        3,
        2,
        1,
    )
    assert result["best_fit"]["id"] == "previous_conflict"
    assert result["best_eligible_and_signed"]["id"] == "good"
    assert result["also_within_training_nmse_reference"] == 0
