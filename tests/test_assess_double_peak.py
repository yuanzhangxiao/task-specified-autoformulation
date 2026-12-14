"""Check the paired decision and the supplemental target inequalities."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts import assess_double_peak as a
from scripts import polish_double_peak as p
from scripts import protect_double_peak as r
from tests.test_double_peak import _curve
from tests.test_multifeature_refit import example


def test_separate_targets_prevent_compensating_errors_and_ignore_initial():
    err = np.zeros((2, 8, 2))
    err[0, :, 0] = 0.2
    err[1, :, 0] = 2.0
    err[:, [0, 4], 0] = 100.0
    err[:, :, 1] = 0.5
    events = [slice(0, 4), slice(4, 8)]
    assert r.target_slacks(err, events, [1, 2]) == pytest.approx(
        np.array([[0.96, -0.2], [-1, -1]])
    )


def test_decline_bounds_and_jacobian_for_ordered_turning_points():
    meal = replace(example(), measured=_curve())
    rng = np.random.default_rng(13)
    a0 = np.zeros((81, 2))
    a0[:, 1] = rng.normal(size=81)
    for func in [
        lambda v: r.reversal_slacks(meal, v, 3),
        lambda v: p.local_features([meal], v, 3),
    ]:
        result = func(a0)
        finite = (
            func(a0[:, :1] + 1e-5 * a0[:, 1:]) - func(a0[:, :1] - 1e-5 * a0[:, 1:])
        ) / (2e-5)
        np.testing.assert_allclose(finite[:, 0], result[:, 1], atol=1e-7)
    assert np.all(r.reversal_slacks(meal, a0, 3)[:, 0] > 0)
    a0[25, 0] = -10.0
    assert r.reversal_slacks(meal, a0, 3)[-1, 0] < 0
    assert r.reversal_slacks(meal, -a0, 3)[0, 0] < 0


def test_an_extra_peak_after_the_maximum_is_also_a_failure():
    meal = replace(example(), measured=_curve())
    row = {"trajectory_id": meal.key, "predicted": {"I": meal.measured.copy()}}
    assert not a.comparisons([meal], [row])[meal.key]["issues"]
    row["predicted"]["I"][70] = 40.0
    assert "additional_peaks" in a.comparisons([meal], [row])[meal.key]["issues"]


def _report():
    b = {
        "passed": True,
        "regressions": [],
        "shape": {"issues": []},
        "pairs": {"m": {"issues": []}},
        "loss_ratio": {"Gp": 1, "I": 0.44, "U": 1.5},
    }
    return {"paired_stop": True, "branches": {s: deepcopy(b) for s in a.f.STARTS}}


def test_gate_separates_shape_support_from_target_preservation():
    report = _report()
    assert not a.gate(report)
    assert a.gate(report, 1.1) == ["target"]
    report["issues"] = a.gate(report)
    advice = a.feedback({"meal3": {"modes": {"joint": report}}})
    assert advice["qualified_for_shape_review"] == {
        "meal3-joint": {"Gp": 1, "I": 0.44, "U": 1.5}
    }
    assert not advice["within_ten_percent_each_target"]
    assert not advice["replace_parent"]


@pytest.mark.parametrize(
    "problem", ["paired_stop", "regressions", "passed", "shape", "pairs"]
)
def test_no_relaxing_an_earlier_requirement(problem):
    report = _report()
    second = report["branches"]["slower"]
    if problem == "paired_stop":
        report[problem] = False
    else:
        second[problem] = {
            "regressions": ["train_001"],
            "passed": False,
            "shape": {"issues": ["height"]},
            "pairs": {"m": {"issues": ["dip_size"]}},
        }[problem]
    assert a.gate(report)


def test_requires_repeated_ablations_and_excludes_unavailable_endpoints():
    report = _report()
    report["issues"] = []
    for name, branch in report["branches"].items():
        branch["removal_diagnostic"] = {
            "full": {"a": {"issues": []}, "b": {"issues": []}},
            "no_square": {
                "a": {"issues": ["direction"]},
                "b": {"issues": ["dip_size"] if name == "slower" else []},
            },
            "no_product": {"failed": True},
        }
    result = a.feedback({"meal3": {"modes": {"joint": report}}})
    assert result["fixed_coefficient_losses_both_starts"] == {
        "meal3-joint": {"no_square": ["a"]}
    }
    assert result["target_regressions_over_ten_percent"] == {"meal3-joint": ["U"]}


def test_drive_linear_decomposition_counts_the_product_once_before_clipping():
    from scripts.explain_double_peak import breakdown

    params = {
        "auto1r": np.log(np.sqrt(300)),
        **{f"shapeGain{i}": i + 1 for i in range(4)},
    }
    signals = {
        "F": np.array([1.0, 0.0]),
        "Gp": np.array([2.0, 1.0]),
        "S": np.array([2.0, 0.0]),
        "I": np.array([3.0, 1.0]),
    }
    expr = "max(0, Gp-2+shapeGain0*F+shapeGain1*F*Gp+shapeGain2*S+shapeGain3*S**2)"
    r = breakdown(expr, params, signals)
    np.testing.assert_allclose(r["meal"], [5, 0])
    np.testing.assert_allclose(r["glucose"], [22, 0])
    np.testing.assert_allclose(r["target"], [27, 0])
    np.testing.assert_allclose(r["slope"], [24, -1])
    with pytest.raises(ValueError, match="separate"):
        breakdown(
            expr.replace("shapeGain0*F", "shapeGain2*shapeGain0*F"), params, signals
        )
    with pytest.raises(ValueError, match="Missing simulated signal"):
        breakdown(expr, params, {"I": signals["I"]})
