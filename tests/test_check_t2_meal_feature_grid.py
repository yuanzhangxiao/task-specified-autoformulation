"""Keep all fitted coefficients and cohort choices frozen during a grid replay."""

import pytest

from scripts import check_t2_meal_feature_grid as grid


def test_grid_refines_only_the_solver_and_rejects_mismatched_family():
    original = {"reference": {"parent": {"substeps": 2}}, "alpha": [0.3]}
    refined, steps = grid.refine(original, "baseline")
    assert steps == 2 and refined == {
        "reference": {"parent": {"substeps": 8}},
        "alpha": [0.3],
    }
    assert original["reference"]["parent"]["substeps"] == 2
    model = {
        "protocol": grid.study.model.PROTOCOL,
        "mode": "joint",
        "anchor": "parent",
        "penalty": "weak",
        "baseline": original,
        "beta": [0.7],
    }
    finer, _ = grid.refine(model, "joint.parent.weak")
    assert finer["baseline"] == refined
    assert finer["beta"] == model["beta"]
    with pytest.raises(ValueError, match="Unknown"):
        grid.refine(model, "peak.parent.weak")
    with pytest.raises(ValueError, match="resolution"):
        grid.refine({"reference": {"parent": {"substeps": 0}}}, "baseline")
