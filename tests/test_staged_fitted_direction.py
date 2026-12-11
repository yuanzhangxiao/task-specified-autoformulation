"""The signed sensitivity is derived from the same fitted staged expression compiler."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import staged_fitted_direction as audit
from autoformalism.research import trajectory_function_fitting as rollout
from autoformalism.staged_topology import content_hash


def fixture(*, observed_equation="direct*I + via*M", output_kind="algebraic"):
    # The generated driver enters the output directly and through assigned memory.
    graph = {
        "variable_types": {"I": "differential", "M": "differential", "y": output_kind},
        "sources": {"I": ["u"], "M": ["I"], "y": ["I", "M"]},
        "initializers": {
            "I": {"mode": "observed_initial", "channel": "I"},
            "M": {"mode": "value", "scope": "shared_training"},
        },
    }
    if output_kind == "differential":
        graph["initializers"]["y"] = {"mode": "observed_initial", "channel": "y"}
    formula = {
        "equations": {"I": "u", "M": "lag*I", "y": observed_equation},
        "parameters": {"direct": 0.1, "lag": 0.2, "via": 0.3},
        "initializers": {"M": "0"},
    }
    fitted = {
        "status": "fitted",
        "parameters": {"direct": 2.0, "lag": 3.0, "via": -5.0},
    }
    row = {
        "trajectory_id": "train_001",
        "time": [0, 1, 2],
        "targets": {"I": [1, 2, 4], "y": [0, 1, 2]},
        "inputs": {"u": [1, 1, 3]},
        "auxiliaries": {},
        "covariates": {},
    }
    rule = {
        "id": "r",
        "kind": "delayed_action",
        "driver": "I",
        "source": "I",
        "target": "y",
        "readout": "output",
        "expected_sign": 1,
        "public_requirement": "A delayed effect",
        "interpretation": "Signed local response",
        "sign_basis": "Positive delayed action",
    }
    return (
        graph,
        formula,
        fitted,
        [row],
        [rule],
        [{"requirement_id": "r", "memory_states": ["M"]}],
    )


def sign(args):
    g, f, fit, rows, rules, mem = args
    fit = fit | {
        "graph_sha256": content_hash(g),
        "formula_sha256": content_hash(rollout.validate_formula(g, f)),
    }
    return audit.audit_staged_directions(g, f, fit, rows, rules, mem)["findings"][0]


@pytest.mark.parametrize("output_kind,order", [("algebraic", 1), ("differential", 2)])
def test_assigned_latent_path_cannot_borrow_direction_from_parallel_direct_path(
    output_kind, order
):
    r = sign(fixture(output_kind=output_kind))
    assert r["status"] == "fail"
    w = r["witness"]
    assert w["derivative_order"] == order and w["gain"] == pytest.approx(-15.0)
    assert w["total_response"]["derivative_order"] == order - 1
    assert w["total_response"]["gain"] == pytest.approx(2.0)


def test_supplied_driver_through_two_integrators_matches_small_step_replay():
    args = fixture(observed_equation="direct*I + via*M", output_kind="differential")
    graph, form, fit, _, rules, _ = args
    rules[0].update(kind="causal_response", driver="u", source="u")
    r = sign(args)
    assert r["status"] == "pass" and r["witness"]["derivative_order"] == 2
    model = rollout._Rollout(graph, form, ["y"], 2)
    params = [fit["parameters"][n] for n in model.parameters]
    x = np.zeros(len(model.states))
    step = 1e-5
    x1 = model.step(x, params, [1], [1], step)
    y1 = float(model.observe(x1, params, [1]))
    assert y1 * 2 / step**2 == pytest.approx(r["witness"]["gain"], abs=1e-4)


def test_operating_point_dependent_gain_and_cancelled_paths_are_unresolved():
    args = fixture(observed_equation="direct*I + via*M*M")
    assert sign(args)["status"] == "unresolved"
    g, f, _, _, _, memories = fixture()
    g["variable_types"]["M2"] = "differential"
    g["sources"].update(M2=["I"], y=["I", "M", "M2"])
    g["initializers"]["M2"] = deepcopy(g["initializers"]["M"])
    f["equations"].update(M2="lag*I", y="direct*I + via*M - via*M2")
    f["initializers"]["M2"] = "0"
    memories[0]["memory_states"].append("M2")
    _, _, fit, rows, rules, _ = fixture()
    r = sign((g, f, fit, rows, rules, memories))
    assert r["status"] == "unresolved" and "cancel" in r["reason"]


def test_algebraic_composition_and_returning_path_through_target():
    g, f, fit, rows, rules, mem = fixture(output_kind="differential")
    g["variable_types"]["P"] = "algebraic"
    g["sources"].update(P=["M"], y=["I", "P"])
    f["equations"].update(P="M*M", y="direct*I+via*P")
    assert sign((g, f, fit, rows, rules, mem))["status"] == "unresolved"
    f["equations"]["P"] = "2*M"
    assert sign((g, f, fit, rows, rules, mem))["witness"]["gain"] == pytest.approx(-30)
    # Input reaches y directly and then returns to y via the assigned memory.
    g["sources"]["M"] = ["y"]
    f["equations"]["M"] = "lag*y"
    r = sign((g, f, fit, rows, rules, mem))
    assert r["witness"]["derivative_order"] == 3
    assert r["witness"]["gain"] == pytest.approx(-60)


def test_missing_memory_resolution_and_identification_limit_are_explicit():
    g, f, fit, rows, rules, mem = fixture()
    assert sign((g, f, fit, rows, rules, []))["status"] == "unresolved"
    fit["parameters"]["via"] = 1e-21
    r = sign((g, f, fit, rows, rules, mem))
    assert r["status"] == "unresolved" and "threshold" in r["reason"]
    fit["parameters"]["via"] = 1
    rules[0]["identification_limit"] = "Only net flux is observed."
    r = sign((g, f, fit, rows, rules, mem))
    assert (
        r["status"] == "unresolved" and r["reason"] == rules[0]["identification_limit"]
    )


def test_refuses_test_data_and_wrong_parameter_provenance():
    g, f, fit, rows, rules, mem = fixture()
    fit.update(graph_sha256=content_hash(g), formula_sha256="different")
    with pytest.raises(ValueError, match="fitted vector"):
        audit.audit_staged_directions(g, f, fit, rows, rules, mem)
    rows[0]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="train"):
        audit.audit_staged_directions(g, f, fit, rows, rules, mem)
