"""The sensitivity check is fixed before scoring and never changes a selection."""

import numpy as np
import pytest

from scripts.flow_verifier import observation, precision
from scripts.independent_verifier.measurement import Pair


def test_enroll_only_all_step_controls_or_pure_numerical_issues():
    good = {"pass": True, "reason": "opposes"}
    mesh = {"pass": False, "reason": "changed_response"}
    domain = {"pass": False, "reason": "outside_state_domain"}
    e = {
        "expected": [1, 1],
        "missing_controls": False,
        "attribution": {"a": [good, good], "b": [mesh, good], "c": [domain, good]},
    }
    check = {"kind": "opposing_recovery", "role": "required", "evidence": e}
    items = {"models": {"fit": {"checks": [check]}}}
    assert [r[-1] for r in precision.cohort({"pair": items})] == ["a", "b"]
    e["missing_controls"] = True
    assert not list(precision.cohort({"pair": items}))
    e["missing_controls"] = False
    e["expected"].append(1)
    with pytest.raises(ValueError):
        list(precision.cohort({"pair": items}))


def test_original_drift_remains_in_direction_margins():
    pair = Pair(1, 0, 0, 3, (0,), (1, 2, 3))
    a = observation.Paths(
        np.array([[0, 0, 0, 0], [0, 1, 0.7, 0.1], [0, 1, 1, 1.0]]), ("", "", "")
    )
    ref = a.values[:2].copy()
    assert precision.evaluate_pair(a, a, ref, 1, pair, 1)["pass"]
    ref[1, 1] = 0.1
    assert not precision.evaluate_pair(a, a, ref, 1, pair, 1)["pass"]
    b = observation.Paths(a.values * 1.01, a.issues)
    assert (
        precision.evaluate_pair(a, b, ref, 1, pair, 1)["reason"]
        == "solver_disagreement"
    )
    c = observation.Paths(a.values, ("", "", "outside_output_domain"))
    assert precision.evaluate_pair(c, a, ref, 1, pair, 1)["reason"] == "domain"
