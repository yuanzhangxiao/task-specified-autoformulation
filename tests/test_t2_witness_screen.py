"""The screen audit diagnoses misses without exposing omitted events to scoring."""

import pytest

from scripts import check_t2_witness_screen as study


def test_rows_exclude_omitted_and_preserve_selection_order():
    split = {
        "fit_ids": ["train_0"],
        "selection_ids": ["train_1"],
        "assessment_ids": ["train_2"],
    }
    # Deliberately withhold train_2 entirely from the row mapping.
    rows = {k: {"trajectory_id": k} for k in ("train_0", "train_1")}
    fit, select = study.permitted_rows(rows, split)
    assert fit == [rows["train_0"]] and list(select) == ["train_1"]
    for change in (
        {"assessment_ids": ["train_0"]},
        {"selection_ids": ["train_1", "train_1"]},
        {"fit_ids": ["validation_0"]},
    ):
        with pytest.raises(ValueError, match="disjoint"):
            study.permitted_rows(rows, split | change)


def test_misses_require_independent_improvement_and_all_existing_guards():
    def row(loss, curve, guard=True):
        return {
            "witness_loss": loss,
            "curve_loss": curve,
            "protected": {"peak": guard},
            "added_parameters": 1,
        }

    evidence = {
        "parent": row(1.0, 1.0),
        "linear": row(0.9, 0.7),
        "effect": row(0.8, 0.65),
        "tie": row(0.9, 0.7),
        "lost_guard": row(0.01, 0.01, False),
        "already_advanced": row(0.05, 0.05),
    }
    compare = study.compare(
        evidence,
        ["effect", "tie", "lost_guard", "already_advanced"],
        ["already_advanced"],
    )
    assert compare["parent"]["missed"] == ["effect", "tie"]
    assert compare["linear"]["missed"] == ["effect"]
