"""Verify allocation and assessment barriers without opening a benchmark split."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import run_t2_exploratory_fits as run


def test_allocations_precede_selection_and_bind_fitting_profiles(tmp_path, monkeypatch):
    source = tmp_path / "source"
    parents = tmp_path / "parents"
    split = {
        "fit_ids": ["train_a"],
        "selection_ids": ["train_b"],
        "assessment_ids": ["train_c"],
    }
    parent = sealed_write(
        parents / "decisions/f.json", {"chosen_sha256": {"simulated": "endpoint"}}
    )
    previous = sealed_write(
        source / "plan.json", {"parent_decisions": {"f": parent["artifact_sha256"]}}
    )
    edits = {
        "saturate:glucose": ("glucose", None),
        "gate:meal:glucose": ("meal", "glucose"),
    }
    rows = {
        k: {"id": k, "rank": [0], "source": name, "modifier": factor, "resolved": False}
        for k, (name, factor) in edits.items()
    }
    inputs = {"fold": "f", "plan": previous["artifact_sha256"], "parent": "endpoint"}
    sealed_write(
        source / "nominations/f.json",
        {
            "inputs": inputs,
            "value": {
                "fit_ids": ["train_a"],
                "triggers": {"train_a": {"passed": False}},
                "supported": [],
                "generated": list(rows),
                "candidates": rows,
            },
        },
    )
    monkeypatch.setattr(run.prior, "DEFAULT", source)
    monkeypatch.setattr(run.prior.last, "SOURCE", parents)
    plan = {
        "panels": {"f": split},
        "source_plan": previous["artifact_sha256"],
        "artifact_sha256": "plan",
    }
    result = run.allocate_folds(tmp_path / "campaign", plan)
    selected = result["folds"]["f"]["allocations"]
    assert selected["screened"] == []
    assert set(selected["exploratory"]) == set(edits)
    assert selected["two_hypotheses"] == list(run.NAMED)
    assert run.allocate_folds(tmp_path / "campaign", plan) == result
    with pytest.raises(ValueError, match="fitting events"):
        run.allocate_folds(
            tmp_path / "other",
            plan | {"panels": {"f": split | {"fit_ids": ["train_b"]}}},
        )


def test_assess_requires_ledger_for_every_fold_before_accessing_any_rows(
    tmp_path: Path,
):
    allocation = sealed_write(
        tmp_path / "allocations.json", {"plan": "plan", "folds": {}}
    )
    plan = {"panels": {"f": {}}, "artifact_sha256": "plan"}
    with pytest.raises(ValueError, match="all folds"):
        run.assess(
            tmp_path,
            plan,
            {
                "plan": "plan",
                "allocations": allocation["artifact_sha256"],
                "decisions": {},
            },
            {},
        )


def test_reject_invalid_run_settings(tmp_path):
    with pytest.raises(ValueError, match="workers"):
        run.run(tmp_path, workers=0)
    with pytest.raises(ValueError, match="budget"):
        run.plan_trial(tmp_path, {}, 1)
