"""The infusion contrast changes exactly one existing parameter on matched events."""

from copy import deepcopy

import pytest

from scripts import audit_t2_matched_infusion_contrast as audit
from tests.test_report_t2_meal_history_revision import toy_receipt


def matched_rows():
    rows = {}
    for key in ("train_000", audit.REFERENCE, audit.INFUSED):
        r = toy_receipt(key, "full")
        rows[key] = r | {
            "targets": r["observed"],
            "covariates": {},
            "auxiliaries": {"Gt": [1, 1 if key == audit.REFERENCE else 2]},
        }
    return rows


def test_support_uses_initial_covariates_and_all_dose_histories():
    rows = matched_rows()
    support = audit.matched_support(rows)
    assert support["matched_meal_g"] == 1
    assert support["first_interval"] == 69
    assert support["largest_cumulative_dose_pmol_per_kg"] == 50
    assert support["infused_events"] == 1
    rows["train_000"]["inputs"][audit.ode.INFUSION][0] = 1
    with pytest.raises(ValueError, match="exactly one"):
        audit.matched_support(rows)
    rows = matched_rows()
    rows[audit.INFUSED]["auxiliaries"]["Gt"][0] = 2
    with pytest.raises(ValueError, match="initial observations"):
        audit.matched_support(rows)


def test_changing_infusion_gain_preserves_all_other_parameters():
    model = {
        "reference": {"parent": {"parameters": {"i_infusion": 0.1, "k": 2}}},
        "weights": [1, 2],
    }
    expected = deepcopy(model)
    expected["reference"]["parent"]["parameters"]["i_infusion"] = 0.3
    assert audit.change_gain(model, 0.3) == expected
    assert model["reference"]["parent"]["parameters"]["i_infusion"] == 0.1


def test_export_only_a_qualified_pruned_endpoint(tmp_path):
    model = {
        "reference": {"parent": {"parameters": {"i_infusion": 0}}},
        "fit_ids": ["train_000"],
    }
    result = {
        "qualification": {"passed": False},
        "gain_fit": {"gain": 0.02},
        "artifact_sha256": "audit",
        "identity": {"model": "source"},
    }
    audit.export_qualified(result, model, tmp_path)
    assert not (tmp_path / "calibrated-model.json").exists()
    result["qualification"]["passed"] = True
    audit.export_qualified(result, model, tmp_path)
    file = audit.sealed_read(tmp_path / "calibrated-model.json")
    assert file["source"] == "source" and file["evidence"] == "audit"
    assert file["endpoint"]["reference"]["parent"]["parameters"]["i_infusion"] == 0.02


def test_pruned_source_rejects_a_different_frozen_selection(tmp_path):
    rows = {"train_001": {}}
    plan = audit.sealed_write(
        tmp_path / "plan.json",
        {
            "training": audit.content_sha256(rows),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    audit.sealed_write(
        tmp_path / "decisions/full.json",
        {
            "inputs": {"plan": plan["artifact_sha256"]},
            "value": {
                "selected": 1,
                "accepted_sizes": [1],
                "source_size": 2,
                "fold": "full",
                "status": "qualified",
                "fit_cap": 1,
                "endpoint": {"centers": [1]},
            },
        },
    )
    audit.sealed_write(
        tmp_path / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "folds": {"full": "different"},
        },
    )
    with pytest.raises(ValueError, match="sealed selection"):
        audit.read_pruned(tmp_path, rows)
