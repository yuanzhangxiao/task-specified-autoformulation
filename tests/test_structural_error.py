"""Structural restrictions survive arbitrary shared coefficients and solver stops."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import candidate_fitting, memory_symmetry
from autoformalism.research import structural_error as audit
from autoformalism.research import trajectory_function_fitting as solver
from tests.test_candidate_fitting import _case as candidate
from tests.test_memory_symmetry import _case as pulses


def _panel(eq="a*u"):
    contract = {"targets": ["y"]}
    graph = {
        "variable_types": {"y": "differential"},
        "sources": {"y": ["u"]},
        "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
    }
    formula = {
        "equations": {"y": eq},
        "initializers": {},
        "parameters": {"a": 1.0},
    }
    train = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1],
            "inputs": {"u": [u, u]},
            "targets": {"y": [10, y]},
            "covariates": {},
            "auxiliaries": {},
        }
        for i, (u, y) in enumerate(zip([-1, 0, 1], [10, 8, 12], strict=True))
    ]
    return contract, {"graph": graph, "formula": formula}, train


def test_contrast_and_squared_error_have_different_normalizations():
    c, s, rows = _panel()
    report = audit.assess(c, s, rows)
    assert report["groups"][0]["windows"][0]["rank"] == {"y": 2}
    # Residual (1, -2, 1) is perpendicular to the common and u vectors.
    var = np.var([10, 10, 10, 8, 10, 12])
    assert report["training_nmse_lower_bound"] == pytest.approx(6 / (3 * var))
    (witness,) = report["witnesses"]["y"]
    assert witness["minimum_max_error"] == 6 / 4
    assert witness["weights"] == {"train_0": "1", "train_1": "-2", "train_2": "1"}
    assert report["mean_excluded"] and report["pointwise_excluded"]
    assert audit.feedback(report)["action"] == "review_for_mean_limit"
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize(
    "eq", ["a*u**2", "a*u*u", "a*exp(u)", "a/(3+u)", "a*(3+u)**(-1)"]
)
def test_nonlinear_functions_do_not_inherit_affine_contradictions(eq):
    report = audit.assess(*_panel(eq))
    assert report["training_nmse_lower_bound"] == 0
    assert audit.feedback(report)["action"] == "no_exclusion_proved"


def test_same_observation_is_not_an_equality_violation():
    c, s, rows = _panel("a*exp(u)")
    for r in rows:
        r["inputs"]["u"] = [1, 1]
        r["targets"]["y"] = [10, 11]
    report = audit.assess(c, s, rows)
    assert report["training_nmse_lower_bound"] == 0
    assert not report["witnesses"] and not report["pointwise_excluded"]
    rows[1]["targets"]["y"][1] = 9
    rows[2]["targets"]["y"][1] = 13
    point = audit.assess(c, s, rows)["witnesses"]["y"][0]
    assert point["minimum_max_error"] == 2
    assert set(point["weights"]) == {"train_1", "train_2"}


def test_later_excitation_cannot_remove_an_earlier_restriction():
    c, s, rows = _panel()
    for i, row in enumerate(rows):
        row["inputs"]["u"] = [1, 1, i]
        row["time"].append(2)
        row["targets"]["y"].append(12 + i)
    report = audit.assess(c, s, rows)
    assert report["groups"][0]["windows"] == [
        {"start": 1, "end_exclusive": 2, "rank": {"y": 1}},
        {"start": 2, "end_exclusive": 3, "rank": {"y": 2}},
    ]
    assert report["per_target"]["y"] == pytest.approx(
        8 / (3 * 2 * report["scales"]["y"] ** 2)
    )


def test_disjoint_grid_and_target_weighting():
    c, s, rows = _panel()
    c["targets"].append("z")
    s["graph"]["variable_types"]["z"] = "algebraic"
    s["graph"]["sources"]["z"] = ["y"]
    s["formula"]["equations"]["z"] = "y**2"
    other = deepcopy(rows[0])
    other.update(
        trajectory_id="train_3",
        time=[0, 1, 2],
        inputs={"u": [0, 1, 2]},
        targets={"y": [10, 11, 13]},
    )
    rows.append(other)
    for r in rows:
        r["targets"]["z"] = [3 * x for x in r["targets"]["y"]]
    report = audit.assess(c, s, rows)
    assert len(report["groups"]) == 2 and report["per_target"]["z"] == 0
    assert report["training_nmse_lower_bound"] == pytest.approx(
        6 / (4 * 2 * report["scales"]["y"] ** 2)
    )


def test_between_knot_products():
    c, s, rows = _panel("a*u*v")
    s["graph"]["sources"]["y"].append("v")
    for i, r in enumerate(rows):
        # Knot products are all zero. Midpoint products are quadratic in i.
        r["inputs"] = {"u": [i, 0], "v": [0, i]}
        r["targets"]["y"][1] = 10 + i * i / 6
    report = audit.assess(c, s, rows)
    assert report["training_nmse_lower_bound"] == 0
    rollout = solver._Rollout(s["graph"], s["formula"], ["y"], 1)
    records = [rollout.record(r) for r in solver._rows(rows, "train")]
    values = rollout.run(records, [1.0])
    assert [float(y[0, -1]) for y, _ in values] == pytest.approx(
        [10, 10 + 1 / 6, 10 + 4 / 6]
    )


def test_initial_maps_and_nonlinear_feedback_expand_the_state_space():
    c, s, rows = _panel("a*u+z")
    g, f = s["graph"], s["formula"]
    g["sources"].update(y=["u", "z"], z=["y"])
    g["variable_types"]["z"] = "differential"
    g["initializers"]["z"] = {"mode": "map", "state_initials": ["y"]}
    f["initializers"]["z"] = "state0_y"
    f["equations"]["z"] = "y"
    assert audit.assess(c, s, rows)["mean_excluded"]
    g["initializers"]["z"]["public_initials"] = ["w"]
    f["initializers"]["z"] = "state0_y+w"
    for i, r in enumerate(rows):
        r["covariates"]["w"] = int(i == 1)
    assert audit.assess(c, s, rows)["training_nmse_lower_bound"] == 0
    for r in rows:
        r["covariates"]["w"] = 0
    f["equations"]["z"] = "y*y"
    assert audit.assess(c, s, rows)["training_nmse_lower_bound"] == 0


def test_width_limits_abstain_without_renormalizing_other_groups():
    c, s, rows = _panel()
    many = [
        dict(deepcopy(rows[0]), trajectory_id=f"train_many{i}", time=[0, 2])
        for i in range(33)
    ]
    report = audit.assess(c, s, many)
    assert report["status"] == "abstained" and not report["witnesses"]
    assert audit.feedback(report)["action"] == "incomplete"
    partial = audit.assess(c, s, rows + many)
    assert partial["status"] == "partial" and len(partial["omitted"]) == 1
    assert partial["per_target"]["y"] == pytest.approx(
        6 / (36 * partial["scales"]["y"] ** 2)
    )


@pytest.mark.parametrize("split", [True, False])
def test_matches_known_symmetry_and_survives_reordering(split):
    data = pulses(split, mismatch=True)
    reference = memory_symmetry.bound(data)["training_nmse_lower_bound"]
    for key in ("parent_spec", "child_spec"):
        report = audit.assess(data["contract"], data[key], data["train"][::-1])
        assert report["training_nmse_lower_bound"] == pytest.approx(reference)
        assert report["pointwise_excluded"]


def test_rejects_split_scope_and_untrusted_function():
    c, s, rows = _panel()
    rows[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="unique train"):
        audit.assess(c, s, rows)
    rows[0]["trajectory_id"] = "train_0"
    s["graph"]["initializers"]["y"]["scope"] = "per_trajectory"
    with pytest.raises(ValueError, match="shared"):
        audit.assess(c, s, rows)
    s["formula"]["equations"]["y"] = "a*unsafe(u)"
    with pytest.raises(ValueError):
        audit.assess(c, s, rows)


def test_default_feedback_leaves_fit_and_solver_decisions_intact():
    args = candidate()
    legacy = candidate_fitting.fit_candidate(
        *args, calls_per_start=6, diagnose_structure=False
    )
    result = candidate_fitting.fit_candidate(*args, calls_per_start=6)
    assert "structural_error" not in legacy
    assert result["decision"] == legacy["decision"]
    assert result["search_calls"] == legacy["search_calls"]
    assert (
        result["feedback"]["structural_error"]["optimizer_convergence_assessed"]
        is False
    )
    assert result["structural_error"]["training_nmse_lower_bound"] == 0
    with pytest.raises(ValueError, match="boolean"):
        candidate_fitting.fit_candidate(*args, diagnose_structure="false")


def test_diagnostic_reuse_and_invalidation(monkeypatch):
    c, s, rows = candidate()
    calls = []
    assess = audit.assess

    def trace(*args):
        calls.append("diagnosis")
        return assess(*args)

    def stop(*args, reserve=0):
        assert reserve == 0
        calls.append("optimization")
        return []

    monkeypatch.setattr(audit, "assess", trace)
    monkeypatch.setattr(candidate_fitting, "_pooled", stop)
    monkeypatch.setattr(
        candidate_fitting, "_DIAGNOSTICS", type(candidate_fitting._DIAGNOSTICS)()
    )
    original = candidate_fitting.fit_candidate(c, s, rows)
    assert calls == ["diagnosis", "optimization"]
    original["structural_error"]["per_target"]["y"] = 999
    s["formula"]["parameters"]["a"] += 1
    repeat = candidate_fitting.fit_candidate(c, s, rows, seed=999)
    assert calls == ["diagnosis", "optimization", "optimization"]
    assert repeat["structural_error"]["per_target"]["y"] == 0
    s["formula"]["equations"]["y"] = "a*d + b*u**2 + c*v"
    candidate_fitting.fit_candidate(c, s, rows)
    candidate_fitting.fit_candidate(c, s, rows[:-1])
    assert calls.count("diagnosis") == 3


def test_proof_can_coexist_with_a_budget_stop():
    c, s, rows = candidate()
    for i, row in enumerate(rows):
        row["inputs"]["u"] = [0, i, 0, 0]
        row["targets"]["y"] = [
            3,
            4.5 + 0.2 * i + 0.1 * (i == 1),
            6 + 0.4 * i,
            7 + 0.4 * i,
        ]
    r = candidate_fitting.fit_candidate(c, s, rows, calls_per_start=6)
    assert r["decision"]["action"] == "continue_fit"
    assert not r["numerical_agreement"]
    diag = r["feedback"]["structural_error"]
    assert not diag["mean_excluded"]
    assert diag["action"] == "review_for_local_fidelity"
    assert diag["witnesses"]["y"][0]["minimum_max_error"] == pytest.approx(0.05)


def test_tiny_public_variation_and_renaming_invalidate_no_true_direction():
    c, s, rows = _panel("a*u+v")
    s["graph"]["sources"]["y"].append("v")
    for i, r in enumerate(rows):
        r["trajectory_id"] = f"train_trial_{100 - i}"
        v = float(np.nextafter(1.0, 2.0)) if i == 1 else 1.0
        r["inputs"]["v"] = [v, v]
    assert audit.assess(c, s, rows)["training_nmse_lower_bound"] == 0
    rows[1]["inputs"]["v"] = [1.0, 1.0]
    assert audit.assess(c, s, rows)["mean_excluded"]
