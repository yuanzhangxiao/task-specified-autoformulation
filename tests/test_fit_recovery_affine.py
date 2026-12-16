"""Structural certificate and numerical safeguards for projected RK4 fits."""

import json

import numpy as np
import pytest

from autoformalism.research import fit_recovery_affine as affine
from autoformalism.research.staged_fit_search import Search
from tests.test_fit_information import _example as hidden


def _control(*, equation="a*u + z - exp(rate)*(y-1)", levels=(0, 1), steps=4):
    source = hidden(levels=levels)
    spec = source.spec
    spec["formula"]["parameters"]["rate"] = -1.0
    spec["formula"]["equations"]["y"] = equation
    spec["graph"]["sources"]["y"].append("y")
    for u, row in zip(levels, source.train, strict=True):
        row["targets"]["y"] = [1, 3 + u, 4 + 1.5 * u]
    e = Search(
        source.contract, spec, source.train, {"unused_inputs": [], "fixed": {}}, 0
    )
    e.set_resolution(steps)
    return e, spec["formula"]["parameters"]


def test_projection_with_hidden_initial_replays_and_preserves_original_engine():
    e, p = _control()
    rows = e.records
    report = affine.optional(e, p, budget=200)
    assert report["success"] and report["terminal_matches"]
    assert report["objective"] < 1e-12
    assert report["parameters"] == pytest.approx(
        {"rate": np.log(np.log(2)), "z0": 4 * np.log(2), "a": 2 * np.log(2)}, abs=5e-5
    )
    assert e.records is rows and e.substeps == 4 and e.free.all()
    assert 1 < report["progress"]["fine_replays_in_calls"] < report["calls"] <= 200
    assert report["progress"]["terminal_check"]["eligible"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "equation",
    [
        "a*u + z*y - exp(rate)*y",
        "a*u + a*z - exp(rate)*y",
        "a*u + z - exp(rate+y)*y",
        "a*u + z - exp(rate)*abs(y)",
    ],
)
def test_no_affine_certificate_for_hidden_products_and_nonlinear_calls(equation):
    e, p = _control(equation=equation)
    assert affine.optional(e, p, budget=200) is None


def test_rank_deficiency_budget_and_changed_fixed_coordinate():
    e, p = _control(levels=(0, 0))
    report = affine.optional(e, p, budget=100)
    assert report["stop"] == "numerical_failure" and not report["success"]
    assert report["parameters"] == p
    e, p = _control()
    report = affine.optional(e, p, budget=2)
    assert report["stop"] == "budget" and not report["terminal_matches"]
    assert report["parameters"] == p and report["calls"] == 2
    e.free[e.keys.index("z0")] = False
    with pytest.raises(ValueError, match="fixed"):
        affine.optional(e, p | {"z0": 9.0}, budget=200)


def test_coarse_fit_can_terminate_at_a_grid_dependent_optimum():
    e, p = _control(steps=2)
    result = affine.optional(e, p, budget=200)
    assert result["stop"] == "unqualified_terminal"
    assert not result["success"] and not result["terminal_matches"]
    assert result["terminal"] != result["parameters"]
    diagnostic = result["progress"]
    assert not diagnostic["terminal_check"]["eligible"]
    assert diagnostic["terminal_objective"] < result["objective"]
    assert diagnostic["backoff_probes"] == 8
    assert diagnostic["best_grid_gap"] <= 1e-3
    assert (
        abs(diagnostic["fine_objective"] - result["objective"])
        <= 0.0025 * result["objective"] + 1e-10
    )
