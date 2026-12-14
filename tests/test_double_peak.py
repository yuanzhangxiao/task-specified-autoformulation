"""Independent checks of T2 peak matching and nested response challenges."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.research import double_peak as dp
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.meal_revision_metrics import MEAL
from autoformalism.staged_topology import content_hash
from scripts import run_double_peak as run
from scripts.run_revision_search import prepare
from tests.test_multifeature_refit import example
from tests.test_response_memory import _case


def _parent():
    case = _case()
    (contract, item, rows), prior = case
    contract["external_inputs"][0] = MEAL
    contract["required_paths"][0]["source"] = MEAL
    contract["directions"][0]["source"] = MEAL
    spec = item["spec"]
    spec["graph"]["sources"]["Gp"] = [MEAL]
    spec["formula"]["equations"]["Gp"] = MEAL
    for row in rows:
        row["inputs"][MEAL] = row["inputs"].pop("meal")
    item["support"] = analyze_support(contract, spec, rows)
    for key in ("graph", "formula"):
        prior["fit"][key + "_sha256"] = content_hash(spec[key])
    return case


def _curve(first=15, trough=25, second=48, depth=10):
    return np.interp(
        np.arange(81), [0, first, trough, second, 80], [2, 30, 30 - depth, 50, 3]
    )


def test_distinct_peak_before_main_and_smaller_prominence_floor():
    v = _curve()
    measured = dp.pair(v)
    assert measured["minutes"] == [15, 25, 48]
    assert measured["levels"] == [30, 20, 50]
    assert dp.pair(_curve(depth=0.32))["dip"] == pytest.approx(0.32)
    assert dp.pair(_curve(depth=0.32), floor=1) is None
    assert dp.pair(_curve(trough=18)) is None
    v[49] = 50
    assert dp.pair(v) is None
    for invalid in (np.array([0, np.nan, 0]), v[None, :]):
        with pytest.raises(ValueError, match="finite"):
            dp.pair(invalid)


def test_detected_landmarks_do_not_replace_measured_clock():
    meal = replace(example(start=6), measured=_curve(), center=48)
    assert dp.compare(meal, _curve())["issues"] == []
    assert dp.compare(meal, _curve(depth=3))["issues"] == ["dip_size"]
    assert dp.compare(meal, _curve(second=59))["issues"] == ["landmark_timing"]
    shifted = dp.compare(meal, _curve(first=23, trough=33))
    assert shifted["issues"] == ["direction"]
    assert (
        shifted["on_observed_clock"]
        == _curve(first=23, trough=33)[[15, 25, 48]].tolist()
    )
    extra = _curve()
    extra[35] = 40
    assert "additional_peaks" in dp.compare(meal, extra)["issues"]
    assert "missing_pair" in dp.compare(meal, meal.original)["issues"]
    with pytest.raises(ValueError, match="aligned"):
        dp.compare(meal, _curve()[:-1])
    with pytest.raises(ValueError, match="reversal"):
        dp.compare(example(), _curve())


def test_landmark_jacobian_matches_centered_difference_on_shifted_meals():
    a = replace(example(), measured=_curve(), center=48)
    b = replace(example(start=7, offset=81), measured=a.measured, center=48)
    x = np.zeros((169, 2))
    x[a.section, 0] = x[b.section, 0] = np.cos(a.time)
    x[a.section, 1] = x[b.section, 1] = np.sin(a.time / 4)
    x[81:88] = 1e6
    result = dp.landmarks([a, b], x)
    eps = 1e-5

    def along(d):
        return dp.landmarks([a, b], x[:, 0:1] + d * x[:, 1:])[:, 0]

    np.testing.assert_allclose(
        result[:, 1], (along(eps) - along(-eps)) / (2 * eps), atol=1e-8
    )
    assert np.sum(result**2) == pytest.approx(np.sum(dp.landmarks([a], x) ** 2))
    with pytest.raises(ValueError, match="two-peak"):
        dp.landmarks([example()], x)
    with pytest.raises(ValueError, match="local slopes"):
        dp.landmarks([replace(a, measured=_curve(first=2))], x)


@pytest.mark.parametrize(
    ("family", "extra"),
    [("interaction", 0), ("glucose", 2), ("meal2", 3), ("meal3", 4)],
)
def test_zero_gain_exactly_recovers_the_parent_on_both_infusion_settings(family, extra):
    pytest.importorskip("casadi")
    case = _parent()
    snapshot = deepcopy(case)
    child, derived = dp.edit(case, family)
    assert snapshot == case
    original = prepare(*case[0], 100).engine
    extended = prepare(*child, 100).engine
    assert len(extended.model.states) == len(original.model.states) + extra
    assert derived["fit"]["graph_sha256"] == content_hash(child[1]["spec"]["graph"])
    assert derived["fit"]["formula_sha256"] == content_hash(child[1]["spec"]["formula"])
    gains = [k for k in extended.keys if k.startswith("shapeGain")]
    assert gains and all(derived["fit"]["parameters"][k] == 0 for k in gains)
    changed = extended.start.copy()
    changed[extended.keys.index("shapeGain0")] = 1
    for (parent, _), (nested, _), (active, _) in zip(
        original.model.run(original.records, original.start),
        extended.model.run(extended.records, extended.start),
        extended.model.run(extended.records, changed),
        strict=True,
    ):
        np.testing.assert_array_equal(parent, nested)
        assert not np.array_equal(nested, active)


def test_control_preserves_parent_and_fails_closed_on_edits_or_heldout_rows():
    case = _parent()
    assert dp.edit(case, "control") is case
    with pytest.raises(ValueError, match="Unknown"):
        dp.edit(case, "other")
    case[0][1]["spec"]["formula"]["equations"]["Gp"] = "0"
    with pytest.raises(ValueError, match="parent"):
        dp.edit(case, "glucose")
    case = _parent()
    case[0][2][0]["trajectory_id"] = case[1]["fit_ids"][0] = "test_10"
    with pytest.raises(ValueError, match="training"):
        dp.edit(case, "interaction")


def test_trial_jacobian_accounts_for_coordinate_scaling_and_input_rate(monkeypatch):
    keys = ["auto1r", "revisionGain0", "revisionGain1"]
    units = np.array([2.0, 3.0, 4.0])
    e = SimpleNamespace(
        keys=keys,
        vector=lambda p: np.array([p[k] for k in keys]),
        rows=[0],
        names=["I"],
    )

    def evaluate(z, jac=False):
        p = z * units
        a = np.column_stack((p, np.diag(units))) if jac else p[:, None]
        return a[None, :, :], a[:1], np.vstack([a[0], -a[1], -a[2]])

    model = SimpleNamespace(
        e=e,
        names=keys,
        active=np.arange(3),
        records=[0],
        units=units,
        evaluate=evaluate,
        encode=lambda p: p / units,
    )
    monkeypatch.setattr(run, "setup", lambda c: model)

    def solver(residual, x, jac, **kwargs):
        assert kwargs["max_nfev"] == run.LIMIT
        eps = 1e-6
        grad = jac(x)
        numeric = np.column_stack(
            [
                (residual(x + d) - residual(x - d)) / (2 * eps)
                for d in eps * np.eye(len(x))
            ]
        )
        np.testing.assert_allclose(grad, numeric, atol=1e-6)
        return SimpleNamespace(
            x=x,
            success=False,
            message="budget",
            optimality=1.0,
            cost=1.0,
            nfev=10,
            njev=1,
        )

    monkeypatch.setattr(run, "least_squares", solver)
    trial = run.trial(
        (None, {"fit": {"parameters": dict.fromkeys(keys, 1.0)}}),
        {},
        "control",
        "retained",
    )
    assert not trial["success"] and trial["stop"] == "budget"
    model.active = np.array([0])
    with pytest.raises(ValueError, match="all parameters free"):
        run.controls(model, "control", "retained", {})


def test_intake_requires_pinned_slope_request(monkeypatch):
    monkeypatch.setattr(run, "sealed_read", lambda p: {"artifact_sha256": "different"})
    with pytest.raises(ValueError, match="phase-separation"):
        run.intake()
