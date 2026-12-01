"""Regression checks for interpreting the original meal fits on their own folds."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import audit_t2_interpretable_meals as audit


def scores(passes, nmse):
    return {
        "meal_only": {"complete_with_peaks": list(range(passes))},
        "all": {"nmse": nmse},
    }


def test_checklist_takes_priority_then_nmse_and_parsimony():
    groups = {"unaugmented": scores(0, 0.1), "transit": scores(1, 0.5)}
    assert audit.choose(groups, pulse=False) == "transit"
    assert audit.choose(groups, pulse=True) == "unaugmented"
    groups["transit"] = scores(0, 0.08)
    assert audit.choose(groups, pulse=False) == "transit"
    groups["transit"] = scores(0, 0.1)
    assert audit.choose(groups, pulse=False) == "unaugmented"


def test_endpoint_provenance_and_inherited_pulse(tmp_path):
    split = {"fit_ids": ["a"], "selection_ids": ["b"], "assessment_ids": ["c"]}
    p = {"parent": {"fit_ids": ["a"]}, "choice": {"gain": 4}, "calibration": {"s": 1}}
    t = {"fit_ids": ["a"], "reference": p, "budget": audit.study.BUDGET}
    parent = sealed_write(tmp_path / "parents/fold.json", {"value": p})
    transit = sealed_write(tmp_path / "fits/fold/transit.json", {"value": t})
    decision = sealed_write(
        tmp_path / "decisions/fold.json",
        split
        | {
            "plan": "plan",
            "endpoints": {
                "parent": parent["artifact_sha256"],
                "transit": transit["artifact_sha256"],
            },
        },
    )
    plan = {"artifact_sha256": "plan"}
    lock = {"decisions": {"fold": decision["artifact_sha256"]}}
    models, _ = audit.endpoints(tmp_path, "fold", split, plan, lock)
    assert models["unaugmented"] == p | {"choice": None, "calibration": None}
    assert models["transit"]["reference"]["choice"] == {"gain": 4}
    with pytest.raises(ValueError, match="identity differs"):
        audit.endpoints(tmp_path, "fold", split | {"fit_ids": ["c"]}, plan, lock)
