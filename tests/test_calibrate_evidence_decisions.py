"""Policy evaluation uses only paid evidence and disjoint calibration units."""

from copy import deepcopy

import pytest

from scripts import calibrate_evidence_decisions as study
from scripts import decision_calibration_tasks as simulation


def test_forecast_values_and_unobserved_fit_scores_cannot_change_first_action():
    development = simulation.generate(91, 64)
    policies = study.Policies(development)
    for row in development:
        changed = deepcopy(row)
        for f in study.FAMILIES:
            changed["fits"][f]["loss"] = 129.0
        assert study.observed(row) == study.observed(changed)
        for name in study.POLICIES[1:]:
            plan = policies.choose(name, study.observed(row))
            actions = plan["actions"]
            assert len(actions) == len(set(actions))
            assert sum(study.MENU[a].cost for a in actions) <= study.BUDGET
            if plan["model"]:
                assert f"fit_{plan['model']}" in actions
                assert row["fits"][plan["model"]]["check"] == "open"
            first, _ = policies.next(
                row["context"] if name == "conditional_dp" else "all", ()
            )
            assert actions[:1] == ([first] if first else [])


def test_reference_uses_selection_and_never_can_return_a_rejected_fit():
    policies = study.Policies(simulation.generate(17, 24))
    values = {
        "context": "wide",
        "fits": {
            "simple": {"check": "open", "fit": "2", "selection": 0.1},
            "extended": {"check": "reject", "fit": "failed", "selection": None},
        },
    }
    assert policies.choose("screen_then_fit", values) == {
        "actions": ["check_simple", "check_extended", "fit_simple"],
        "model": "simple",
    }
    with pytest.raises(ValueError, match="Unknown policy"):
        policies.choose("peek_forecast", values)


def test_small_experiment_is_replayable_and_rejects_replacing_calibration_tasks(
    tmp_path,
):
    counts = {"development": 32, "calibration": 8, "audit": 8}
    result = study.run(tmp_path, counts)
    assert result == study.run(tmp_path, counts)
    assert result["gate"]["n_tasks"] == 8
    assert result["gate"]["status"] == "insufficient_evidence"
    assert result["reports"]["audit"]["conditional_dp"]["tasks"] == 8
    with pytest.raises(ValueError, match="frozen artifact differs"):
        study.run(tmp_path, dict(counts, calibration=9))
