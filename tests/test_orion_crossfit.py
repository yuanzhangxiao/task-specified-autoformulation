"""Training-only same-equation recovery and whole-response protections."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import (
    candidate_fitting,
    input_contrast_revision,
    integrated_forecast,
)
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit as oc
from scripts.orion_crossfit_geometry import _linear
from tests.test_candidate_fitting import _case


def _seal(model):
    payload = {k: v for k, v in model.items() if k != "artifact_sha256"}
    return payload | {"artifact_sha256": content_hash(payload)}


def _fixture(*, second=False):
    c, s, rows = _case()
    c["directions"] = []
    if second:
        c["mode"] = "system"
        s["evidence"]["assignments"] = []
        c["targets"].append("q")
        c["target_domains"]["q"] = "positive"
        s["graph"]["variable_types"]["q"] = "differential"
        s["graph"]["initializers"]["q"] = {"mode": "observed_initial", "channel": "q"}
        s["graph"]["sources"]["q"] = ["u"]
        s["formula"]["equations"]["q"] = "g*u"
        s["formula"]["parameters"]["g"] = 1.0
        for i, r in enumerate(rows):
            r["targets"]["q"] = [1, 1.5, 2, 2] if i == 2 else [1] * 4
    engine = candidate_fitting._Engine(
        c, s, rows, candidate_fitting.analyze_support(c, s, rows), 0
    )
    params = s["formula"]["parameters"] | {"a": 1.0, "b": -1.0}
    fit, _ = engine.replay({"parameters": params})
    layout = {
        k: sorted(v)
        for k, v in integrated_forecast.inputs(rows[0]).items()
        if k != "time"
    }
    m = _seal(
        {
            "id": "probe",
            "status": "selected",
            "guarded": False,
            "spec": s,
            "fit": fit,
            "contract": c,
            "layout": layout,
            "pin": "seed",
        }
    )
    return m, rows


@pytest.mark.parametrize("slot", range(4))
def test_multiple_outputs_repair_reversed_effect_and_preserve_accurate_curve(slot):
    model, rows = _fixture(second=True)
    before = deepcopy((model, rows))
    result = oc.solve(model, rows, slot=slot, max_evaluations=16)
    assert result["status"] == "fitted", result
    assert 1 <= result["evaluations"] <= 16 and result["fits"] == 1
    fitted = result["model"]
    assert fitted["spec"] == model["spec"]
    assert fitted["fit"]["parameters"]["c"] == 0.4
    assert fitted["fit"]["parameters"]["b"] == pytest.approx(2.0, abs=0.002)
    assert (model, rows) == before
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    checks = integrated_forecast.predict(
        fitted, [integrated_forecast.inputs(r) for r in rows]
    )
    for r, p in zip(rows, checks, strict=True):
        assert np.allclose(p["q"], r["targets"]["q"], atol=1e-7)
    assert oc.solve(model, rows, slot=slot, max_evaluations=16) == result


def test_seal_budget_and_training_provenance():
    m, rows = _fixture()
    with pytest.raises(ValueError):
        oc.solve(m, rows, slot=4)
    with pytest.raises(ValueError):
        oc.solve(m, rows, max_evaluations=0)
    with pytest.raises(ValueError, match="sealed"):
        oc.solve(m | {"pin": "alien"}, rows)
    bad = deepcopy(rows)
    bad[1]["trajectory_id"] = "val_1"
    with pytest.raises(ValueError, match="train"):
        oc.solve(m, bad)
    with pytest.raises(ValueError, match="Scale"):
        oc.solve(m, rows[:-1])
    result = oc.solve(m, rows, max_evaluations=1)
    assert result["status"] == "unresolved" and result["model"] is None
    assert result["evaluations"] == 1 and result["diagnostics"]["jacobians"] == 0


def _geometry(model, rows, slot=0):
    engine = oc._engine(model, rows)
    replay = engine.replay(model["fit"])
    y = oc._predictions(replay[1], engine.names)
    report = candidate_fitting._describe(engine, *replay)
    return engine, oc.Geometry(engine, report, y, slot), y


def test_cannot_explain_a_second_input_or_changed_auxiliary_as_one_response():
    m, rows = _fixture()
    # The two inputs only change together.
    rows[-1]["inputs"]["d"][1] = 3
    result = oc.solve(m, rows)
    assert result["status"] == "ineligible" and result["fits"] == 0
    assert result["evaluations"] == 0 and result["model"] is None
    assert "no fully matched" in result["reason"]
    rows[-1]["inputs"]["d"][1] = 2
    for i, row in enumerate(rows):
        row["auxiliaries"]["w"] = [0, int(i == 2), 1, 0]
    m["contract"]["auxiliaries"] = m["layout"]["auxiliaries"] = ["w"]
    result = oc.solve(_seal(m), rows)
    assert result["status"] == "ineligible" and "no fully matched" in result["reason"]


def test_companion_shape_and_sign_guards_are_separate_from_adequacy():
    model, rows = _fixture(second=True)
    e, geom, y = _geometry(model, rows)
    pair = next(p for p in geom.focus if p.companion)
    assert e.names[pair.target] == "q" and geom.peak_ok(y)
    distorted = y.copy()
    # A 1% error would still meet the broad 20% accuracy criterion.
    distorted[pair.target, pair.on] += 0.01 * pair.observed
    assert not geom.peak_ok(distorted)
    assert geom.system(distorted)[1][:, 0, 0].max() > 0
    late = y.copy()
    late[pair.target, pair.on.start + pair.peak] -= 0.001
    assert not geom.peak_ok(late)


def test_frozen_parameters_and_unrecognized_domains_are_rejected():
    m, rows = _fixture()
    m["fit"]["parameters"]["c"] += 0.1
    with pytest.raises(ValueError, match="frozen"):
        oc.solve(_seal(m), rows)
    m["contract"]["target_domains"]["y"] = "unexpected"
    with pytest.raises(ValueError, match="target domain"):
        oc.solve(_seal(m), rows)


def test_guarded_replay_required_even_after_local_success(monkeypatch):
    m, rows = _fixture()

    def reject(*args):
        raise ValueError("synthetic forecast veto")

    monkeypatch.setattr(integrated_forecast, "predict", reject)
    result = oc.solve(m, rows, max_evaluations=12)
    assert result["status"] == "unresolved" and result["model"] is None
    checks = result["diagnostics"]["checks"]
    assert 1 <= len(checks) <= 3
    assert all(c["violations"] == ["integrated forecast guard"] for c in checks)


def test_local_response_tangent_matches_centered_perturbations():
    m, rows = _fixture(second=True)
    e, geom, y = _geometry(m, rows, slot=2)
    x = e.vector(m["fit"]["parameters"])
    jac = oc.fit_recovery_search._tangent(e)(x)
    h, q = geom.system(y, jac)
    direction = np.linspace(0.2, 0.7, int(e.free.sum()))
    change = np.zeros_like(x)
    change[e.free] = 1e-5 * direction

    def loss(p):
        predicted = np.concatenate([a for a, _ in e.model.run(e.records, p)], axis=1)
        return geom.system(predicted)[0][0, 0]

    difference = (loss(x + change) - loss(x - change)) / 2e-5
    assert difference == pytest.approx(2 * h[0, 1:] @ direction, rel=1e-6)
    assert np.isfinite(q).all()


def test_revised_lag_and_direct_gains_share_the_same_fitter():
    m, rows = _fixture()
    spec = input_contrast_revision.edit(
        m["spec"],
        m["fit"],
        {"status": "revise", "target": "y", "driver": "u", "baseline": 0.0},
        "both",
        set(),
    )
    engine = candidate_fitting._Engine(
        m["contract"],
        spec,
        rows,
        candidate_fitting.analyze_support(m["contract"], spec, rows),
        0,
    )
    fit, _ = engine.replay({"parameters": spec["formula"]["parameters"]})
    trial = _seal(m | {"spec": spec, "fit": fit})
    result = oc.solve(trial, rows, max_evaluations=20)
    assert result["status"] == "fitted" and result["model"]["spec"] == spec
    info = result["diagnostics"]
    assert info["checks"][-1]["fine_loss"] < info["initial_fine_loss"]
    assert info["fixed"] == ["c"]
    assert info["jacobians"] <= result["evaluations"] <= 20


def test_only_declared_domains_constrain_negative_readings():
    m, rows = _fixture()
    for r in rows:
        r["targets"]["y"] = [v - 5 for v in r["targets"]["y"]]
    blocked = oc.solve(m, rows, max_evaluations=10)
    assert blocked["model"] is None
    m["contract"]["target_domains"]["y"] = "unspecified"
    signed = oc.solve(_seal(m), rows, max_evaluations=10)
    assert signed["status"] == "fitted"
    predictions = integrated_forecast.predict(
        signed["model"], [integrated_forecast.inputs(r) for r in rows]
    )
    assert predictions[0]["y"][0] == -2


def test_restoration_needs_a_nonzero_correction_even_at_zero_gradient():
    # The tangent constraint requires a correction >= 0.1. The local solver
    # reserves another 0.01 for curvature, minimizing displacement.
    h = np.diag([0.0, 1.0])
    q = np.array([_linear(np.array([0.1, -1.0]))])
    move, success = oc._step(h, q, np.array([-1.0]), np.array([1.0]), 1.0)
    assert success and move[0] == pytest.approx(0.11)


def test_unusable_tangent_does_not_authorize_an_endpoint(monkeypatch):
    m, rows = _fixture()
    monkeypatch.setattr(
        oc.fit_recovery_search, "_tangent", lambda e: lambda x: np.array([np.nan])
    )
    result = oc.solve(m, rows)
    assert result["status"] == "unresolved" and result["model"] is None
    assert result["diagnostics"]["stop"] == "nonfinite tangent"
    assert result["evaluations"] == 1
