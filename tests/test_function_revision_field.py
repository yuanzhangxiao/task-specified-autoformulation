"""The fitted and deployed rate is the same expression with the same units."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.function_revision import field, optimize
from scripts.joint_fitting.objective import Point
from tests.test_feedback_paths_campaign import brief
from tests.test_function_revision_geometry import profile


def term():
    return {
        "target": "y1",
        "scale": 0.8,
        "axes": [
            {"name": "u1", "center": 0.25, "scale": 1.0},
            {"name": "z1", "center": 0.0, "scale": 0.5},
        ],
        "term": {
            "operation": "tanh(T)**2",
            "template": "A*X+B*Y",
            "settings": [1.5, -0.75],
        },
    }


def test_expression_and_start_tangents_survive_round_trip():
    b = brief()
    f, d, p = profile()
    model = json.loads(json.dumps(asdict(replace(f.model, hidden=("signed",)))))
    before = field.build(b, model, None)
    aug = field.build(b, model, term())
    x, u, v = np.zeros(2), np.array([0.9, 2.0]), np.r_[p, -0.1, 0.3]
    raw = np.array(before.rhs(x, u, v[:-1])).ravel()
    got = np.array(aug.rhs(x, u, v)).ravel()
    t = 1.5 * np.tanh(0.65) - 0.75 * np.tanh(-0.1 / 0.5)
    assert np.allclose(got - raw, [0.3 * np.tanh(t) ** 2 / 0.8, 0])
    run = integrate.Integrator(aug, d.mesh, integrate.CHECK, tangent=True)
    _, jac = run.run(v)
    for j in (-2, -1):
        step = np.eye(v.size)[j] * 1e-6
        plus, minus = run.run(v + step)[0], run.run(v - step)[0]
        assert np.allclose(jac[:, :, j], (plus - minus) / 2e-6, atol=2e-7)
    formula = field.equations(b, model, term(), v.tolist())
    assert "F(T)" in formula[0] and "F(T) = tanh(T)**2" in formula
    assert any("z1(0)" in s for s in formula)
    assert "C = 0.5" in field.equations(
        b,
        model,
        term()
        | {"term": {"operation": "tanh(C*T)", "template": "A*X", "settings": [1, 0.5]}},
        v.tolist(),
    )


def test_new_dependency_broken_domain_or_unknown_field_cannot_execute():
    f, _, _ = profile()
    a = term()
    for bad in (
        {"target": "z1"},
        {"scale": 0},
        {"scale": True},
        {"scale": np.inf},
        {"term": a["term"] | {"operation": "__import__('os')"}},
        {"term": a["term"] | {"operation": "1/T"}},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            field.extend(f, a | bad)


def test_native_bounds_are_checked_and_terms_refit_jointly():
    f, d, p = profile()
    for a in (None, term()):
        record = optimize.run(brief(), d, asdict(f.model), (p * 0.72).tolist(), a)
        assert record["result"]["loss"] < 1e-8
        assert 0 < record["work"]["calls"] <= 108
        assert 1 <= record["work"]["audits"] <= 2
        assert record["progress"]["stable"]
        assert len(record["result"]["theta"]) == f.count + int(a is not None)
        json.dumps(record, allow_nan=False)
    with pytest.raises(ValueError, match="bounds"):
        optimize.run(brief(), d, asdict(f.model), (-p).tolist(), None)


def test_capped_productive_run_defers_escalation():
    p = [Point(np.array([1.0]), v, True) for v in (9.0, 6.0, 5.0, 4.0)]
    assert not optimize.progress(p, "trf_0")["stable"]
    assert optimize.progress([p[0]] * 4, "trf_0")["stable"]
    assert not optimize.progress([], "unstable")["stable"]
