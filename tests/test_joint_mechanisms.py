"""Check competing paths, joint evidence and training-only restart."""

import json

import numpy as np
import pytest

from scripts import mechanism_evidence as evidence
from scripts import mechanism_rivals as rivals
from scripts import run_joint_mechanisms as study


def _model():
    return {
        "contract": {
            "targets": ["y"],
            "required_inputs": ["u"],
            "required_paths": [
                {"kind": "delayed_path", "source": "v", "target": "y"},
                {"kind": "path", "source": "u", "target": "y"},
            ],
        },
        "spec": {
            "graph": {
                "variable_types": {"z": "differential", "y": "algebraic"},
                "initializers": {
                    "z": {"mode": "map", "public_initials": ["v"], "state_initials": []}
                },
                "sources": {"z": ["z", "v"], "y": ["u", "z"]},
            },
            "formula": {
                "initializers": {"z": "v/2"},
                "equations": {"z": "k*(v/2-z)", "y": "a*u+b*u**2+z"},
                "parameters": {"a": 1.0, "k": 1.0, "b": 1.0},
            },
        },
        "fit": {"parameters": {"a": 1.0, "k": 2.0, "b": 0.5}},
    }


def test_generate_removes_parallel_terms_and_reuses_instantaneous_map():
    pytest.importorskip("casadi")
    parent = _model()
    centers = {"u": 0.0, "v": 0.0, "z": 0.0}
    typed, variants = rivals.generate(parent, centers)
    assert len(typed) == 3 and len(variants) == 6
    assert parent == _model()
    assert {tuple(v["truth"]) for v in variants} == {
        (a, b, b) for a in (True, False) for b in (True, False)
    }
    for v in variants:
        f = v["spec"]["formula"]
        if not v["truth"][1]:
            assert "u" not in f["equations"]["y"]
            # The safe parser can leave b * 0**2 in the equation.
            assert "u" not in v["spec"]["graph"]["sources"]["y"]
            assert f["parameters"]["k"] == 2
        if v["edits"] and v["edits"][0][0] == "current":
            assert "v / 2" in f["equations"]["y"]
            assert "z" not in f["equations"]["y"]
            assert "z" in f["equations"]["z"]
    with pytest.raises(ValueError, match="budget"):
        rivals.generate(parent, centers, limit=3)
    parent["spec"]["formula"]["equations"]["y"] = "unsafe(u)+z"
    with pytest.raises(ValueError):
        rivals.generate(parent, centers)


def test_delayed_means_internal_state_not_feedback_walk():
    clause = {"kind": "delayed_path", "source": "u", "target": "y"}
    src = {"y": ["u", "z"], "z": ["y"]}
    assert not rivals.frontier(clause, src, {"y", "z"}, ["y"])
    src["z"].append("u")
    assert rivals.frontier(clause, src, {"z"}, ["y"]) == ["z"]
    assert not rivals.frontier(clause, src, {"y"}, ["y"])


def test_nested_and_correlated_claims():
    # Equal mass on the three logically possible vectors. One has two encodings.
    truth = np.array([[0, 0], [1, 0], [1, 1], [1, 1]], bool)
    r = evidence.joint(truth, np.log([1, 3, 5, 5]), np.arange(4))
    p, q = r["comparisons"]
    assert p["posterior"] == pytest.approx(8 / 9)
    assert q["posterior"] == pytest.approx(5 / 9)
    assert r["all"]["posterior"] == pytest.approx(5 / 9)
    assert r["all"]["posterior"] != pytest.approx(p["posterior"] * q["posterior"])
    assert r["given_others"][0]["status"] == "missing competitor"
    assert r["given_others"][1]["log_bf"] == pytest.approx(np.log(5 / 3))
    with pytest.raises(ValueError):
        evidence.joint(truth, np.zeros(3), np.zeros(4))


def test_design_equivalence_and_unknown_coverage():
    truth = np.array([[False, True], [True, True]])
    y = np.arange(8.0)[:, None]
    t = np.arange(8.0)
    forecasts = np.stack([y, y], axis=2)
    args = ([t], [y], [forecasts], [1.0], truth, 0.25, 0.1, 0.25)
    r = evidence.assess(*args)
    assert r["comparisons"][0]["status"] == "same predictions"
    assert r["comparisons"][0]["log_bf"] == 0
    assert r["comparisons"][1]["posterior"] is None
    y[0] = 123.0
    assert evidence.assess(*args) == r
    forecasts[:, :, 0] = 0
    q = evidence.assess(*args)
    assert q["comparisons"][0]["posterior"] > 0.99
    with pytest.raises(ValueError):
        evidence.assess([t[2:]], *args[1:])


def test_stable_weights_and_invalid_inputs():
    assert np.allclose(evidence.log_posterior([1e9, 1e9]), -np.log(2))
    with pytest.raises(ValueError):
        evidence.log_posterior([-np.inf, -np.inf])
    with pytest.raises(ValueError):
        evidence.probabilities(np.ones(2), np.ones((2, 1), bool))


def test_study_checkpoint(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        study.run(tmp_path, tmp_path)
    r = study.run(tmp_path)
    assert r == study.run(tmp_path) == json.loads(json.dumps(r, allow_nan=False))
    assert not r["folds"]
    monkeypatch.setattr(study, "LIMIT", 5)
    with pytest.raises(ValueError, match="frozen artifact differs"):
        study.run(tmp_path)


def test_affine_projection_ignores_shared_variation_and_detects_a_missing_direction():
    means = np.array([[0.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    additional = np.array([[2.0, 3.0, 3.0], [3.0, 5.0, 3.0]])
    anchor, basis = evidence.separating_basis(means, additional)
    assert basis.shape == (3, 1)
    np.testing.assert_allclose((means - anchor) @ basis, 0, atol=1e-12)
    np.testing.assert_allclose(abs((additional - anchor) @ basis).ravel(), [1, 3])
    _, none = evidence.separating_basis(means, means)
    assert none.shape == (3, 0)
    with pytest.raises(ValueError):
        evidence.separating_basis(means, means[:, :2])


def test_same_forecast_up_to_one_offset():
    t = np.arange(5.0)
    y = t[:, None]
    m = np.stack([y, y + 40], axis=2)
    truth = np.array([[True], [False]])
    result = evidence.assess([t], [y], [m], [1], truth, 0.25, 0.05, 0)
    assert result["comparisons"][0]["status"] == "same predictions"
    assert result["comparisons"][0]["posterior"] == pytest.approx(0.5)


def test_directional_check_in_prespecified_challenge():
    from scripts.mechanism_controls import simulate

    c = simulate(draws=3000)["challenge"]
    assert c["rank"] == 2
    assert c["flags"]["directional"]["false"] / c["null"] < 0.08
    assert c["flags"]["directional"]["true"] > c["flags"]["both_events"]["true"]


def test_report(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.report_joint_mechanisms import render

    study.run(tmp_path)
    html = render(tmp_path)
    assert "data:image/png;base64," in html and "Brier score" in html
    assert "Logically possible specifications" in html
