"""Keep the uncapped forecast comparison paired and bound to the frozen run."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.calibrate_evidence_decisions import POLICIES, compare
from scripts.report_certified_evidence_decisions import _returned_forecast


def test_report_pairs_shared_returns_and_rejects_foreign_plan(tmp_path):
    plan = sealed_write(
        tmp_path / "plan.json",
        {"batch": 2, "counts": {"audit": 2}, "policies": list(POLICIES)},
    )
    frozen = sealed_write(
        tmp_path / "frozen-policies.json", {"plan": plan["artifact_sha256"]}
    )
    task = {
        "fits": {
            "simple": {"fit": "0", "loss": 0.4},
            "extended": {"fit": "3", "loss": 1.2},
        }
    }
    tasks = {"audit-00000": task, "audit-00001": task}
    batch = sealed_write(
        tmp_path / "audit/batch-00000.json",
        {
            "plan": plan["artifact_sha256"],
            "split": "audit",
            "start": 0,
            "tasks": list(tasks.values()),
        },
    )
    choices = []
    for i, task_id in enumerate(tasks):
        decisions = {}
        for j, policy in enumerate(POLICIES):
            model = ("simple" if j == 0 else "extended") if i == 0 or j == 0 else None
            decisions[policy] = {
                "actions": [f"fit_{model}"] if model else [],
                "model": model,
            }
        choices.append({"id": task_id, "decisions": decisions})
    sealed_write(
        tmp_path / "audit/choices.json",
        {
            "policy": frozen["artifact_sha256"],
            "batch_seals": [batch["artifact_sha256"]],
            "choices": choices,
        },
    )
    _, report = compare(tasks, choices)
    study = {"frozen_policies": frozen["artifact_sha256"], "reports": {"audit": report}}
    assert _returned_forecast(tmp_path, study, plan) == (
        1,
        dict(zip(POLICIES, (0.4, 1.2, 1.2), strict=True)),
    )
    with pytest.raises(ValueError, match="frozen study policy"):
        _returned_forecast(tmp_path, study, plan | {"artifact_sha256": "other"})
