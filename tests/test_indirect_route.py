"""The graph edit removes only the independent external term."""

from copy import deepcopy
from math import log

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.indirect_route import propose


def _case():
    loss = {
        "driver": "flow",
        "baseline": "base",
        "stock": "stock",
        "name": "draw",
        "id": "path_1",
    }
    contract = {
        "mode": "system",
        "targets": ["flow", "stock"],
        "target_domains": {"flow": "nonnegative", "stock": "nonnegative"},
        "external_inputs": ["rain", "pulse"],
        "required_inputs": ["rain", "pulse"],
        "directions": [],
        "units": {"flow": "a", "stock": "b", "rain": "c", "pulse": "d", "base": "e"},
        "auxiliaries": ["base"],
        "removal": loss,
        "requirements": [{"id": "path_1", "text": "Flow delays draw from stock."}],
        "required_paths": [
            {
                "kind": "delayed_path",
                "requirement_id": "path_1",
                "source": "flow",
                "target": "stock",
            }
        ],
        "initialization_mode": "shared_causal_initialization",
    }
    graph = {
        "variable_types": {
            "flow": "differential",
            "stock": "differential",
            "split": "differential",
            "lag": "differential",
            "draw": "algebraic",
        },
        "initializers": {
            "flow": {"mode": "observed_initial", "channel": "flow"},
            "stock": {"mode": "observed_initial", "channel": "stock"},
            "lag": {"mode": "map", "public_initials": ["flow"], "state_initials": []},
            "split": {"mode": "value", "scope": "shared_training"},
        },
        "sources": {
            "flow": ["flow", "rain", "pulse", "split"],
            "stock": ["stock", "draw", "rain", "pulse"],
            "split": ["pulse", "split"],
            "lag": ["flow", "lag"],
            "draw": ["base", "lag"],
        },
    }
    formula = {
        "equations": {
            "flow": "-exp(r)*(flow-4)+rain_gain*rain+direct*pulse+slow*split",
            "split": "pulse-exp(q)*split",
            "stock": "-exp(s)*(stock-20)-abs(loss)*draw+extra*pulse+rain",
            "lag": "exp(log_lag)/8*(flow/4-lag)",
            "draw": "base+abs(read)*lag",
        },
        "initializers": {"lag": "flow/4", "split": "0"},
        "parameters": {
            "r": log(0.1),
            "q": log(0.5),
            "s": log(0.1),
            "log_lag": 0.0,
            "direct": 1.0,
            "slow": -0.1,
            "rain_gain": 0.5,
            "loss": 0.6,
            "read": 0.5,
            "extra": 0.2,
        },
    }
    evidence = {
        "assignments": [{"requirement_id": "path_1", "memory_states": ["lag"]}],
        "offsets": {},
    }
    return contract, {"graph": graph, "formula": formula, "evidence": evidence}


def _propose(c, spec, **overrides):
    kw = {
        "driver": "pulse",
        "target": "flow",
        "parameters": spec["formula"]["parameters"],
    }
    return propose(c, spec, **(kw | overrides))


def _predict(spec, params):
    model = solver._Rollout(spec["graph"], spec["formula"], ["flow", "stock"], 4)
    records = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3, 4, 5],
            "inputs": {"rain": [0, 1, 0, 1, 0, 0], "pulse": [0, 0, i, i, 0, 0]},
            "targets": {"flow": [4] * 6, "stock": [20] * 6},
            "auxiliaries": {"base": [1] * 6},
            "covariates": {},
        }
        for i in (0, 1)
    ]
    items = [model.record(row) for row in solver._rows(records, "train")]
    return np.stack(
        [y for y, _ in model.run(items, [params[k] for k in model.parameters])]
    )


def test_exact_zero_direct_term_and_preserved_indirect_response():
    c, s = _case()
    p = s["formula"]["parameters"] | {"extra": -0.42, "log_lag": 0.7}
    before = deepcopy((c, s, p))
    result = _propose(c, s, parameters=p)
    assert (c, s, p) == before
    assert result == _propose(c, s, parameters=p)
    assert result["downstream"] == "stock" and result["memory"] == "lag"
    assert result["readout"] == "draw" and result["direct_gain"] == "extra"
    assert result["rate_parameter"] == "log_lag"
    assert result["rate_scale"] == 8 and result["input_scale"] == 4
    assert result["readout_gain"] == "read" and result["loss_gain"] == "loss"
    child, cp = result["spec"], result["parameters"]
    assert child["evidence"] == s["evidence"]
    assert (
        cp
        == child["formula"]["parameters"]
        == {k: v for k, v in p.items() if k != "extra"}
    )
    assert "pulse" not in child["graph"]["sources"]["stock"]
    assert "pulse" not in child["formula"]["equations"]["stock"]
    original, after = _predict(s, p), _predict(child, cp)
    np.testing.assert_array_equal(_predict(s, p | {"extra": 0.0}), after)
    np.testing.assert_array_equal(original[0], after[0])
    np.testing.assert_array_equal(original[:, 0], after[:, 0])
    assert after[1, 1, -1] < after[0, 1, -1]
    assert not np.array_equal(original[1, 1], after[1, 1])


def test_nested_stock_balance_reversed_product_and_zero_centering():
    c, s = _case()
    s["formula"]["equations"].update(
        stock="exp(s)/7*(20+3*(rain+abs(loss)*(-draw)+((pulse-0)/4)*extra)-stock)",
        lag="(flow-lag)*exp(log_lag)",
    )
    result = _propose(c, s)
    assert result["rate_scale"] == result["input_scale"] == 1
    p = s["formula"]["parameters"] | {"extra": 0.0}
    np.testing.assert_array_equal(
        _predict(result["spec"], result["parameters"]), _predict(s, p)
    )


@pytest.mark.parametrize(
    ("lhs", "original", "replacement"),
    [
        ("stock", "extra*pulse", "extra*(pulse-2)"),
        ("stock", "extra*pulse", "extra*pulse+pulse"),
        ("stock", "extra*pulse", "extra*pulse*stock"),
        ("stock", "extra*pulse", "extra*pulse**2"),
        ("stock", "extra*pulse", "extra*pulse+extra*rain"),
        ("stock", "-exp(s)", "exp(s)"),
        ("stock", "-abs(loss)", "+abs(loss)"),
        ("stock", "-abs(loss)", "-loss"),
        ("stock", "-abs(loss)", "-(abs(loss)+1)"),
        ("draw", "base+", "base-"),
        ("draw", "base+", "2*base+"),
        ("draw", "abs(read)", "read"),
        ("draw", "*lag", "*lag**2"),
        ("lag", "/8", "/(-8)"),
        ("lag", "flow/4", "-flow/4"),
        ("lag", "-lag", "+lag"),
        ("lag", "exp(log_lag)", "log_lag"),
    ],
)
def test_uncertain_signs_nonlinearity_or_shared_direct_gain_abstain(
    lhs, original, replacement
):
    c, s = _case()
    eq = s["formula"]["equations"]
    eq[lhs] = eq[lhs].replace(original, replacement)
    assert _propose(c, s) is None


@pytest.mark.parametrize("parameter", ["read", "extra", "loss", "log_lag"])
def test_reject_a_coordinate_shared_with_an_initializer(parameter):
    c, s = _case()
    s["formula"]["initializers"]["split"] = parameter
    assert _propose(c, s) is None


@pytest.mark.parametrize(
    ("lhs", "dependency"),
    [
        ("stock", "flow"),
        ("stock", "split"),
        ("stock", "lag"),
        ("flow", "stock"),
        ("flow", "draw"),
        ("flow", "lag"),
    ],
)
def test_deny_bypass_feedback_or_shared_use(lhs, dependency):
    c, s = _case()
    s["graph"]["sources"][lhs].append(dependency)
    s["formula"]["equations"][lhs] += "+" + dependency
    assert _propose(c, s) is None


def test_preserve_actual_binding_and_require_external_driver():
    c, s = _case()
    assert _propose(c | {"removal": None}, s) is None
    assert _propose(c | {"required_paths": []}, s) is None
    assert _propose(c | {"balance": True}, s) is None
    assert _propose(c, s, target="stock") is None
    assert _propose(c, s, driver="flow") is None
    assert _propose(c, s, driver="rain") is None
    s["evidence"]["assignments"][0]["memory_states"] = ["lag", "split"]
    assert _propose(c, s) is None
    s["evidence"]["assignments"][0]["memory_states"] = ["split"]
    assert _propose(c, s) is None


def test_initial_driver_would_leave_a_second_route():
    c, s = _case()
    s["graph"]["initializers"]["lag"]["public_initials"].append("pulse")
    s["formula"]["initializers"]["lag"] += "+pulse"
    assert _propose(c, s) is None


def test_parameter_mismatch_and_invalid_syntax_fail_validation():
    c, s = _case()
    with pytest.raises(ValueError, match="complete"):
        _propose(c, s, parameters={})
    p = s["formula"]["parameters"] | {"extra": float("inf")}
    with pytest.raises(ValueError):
        _propose(c, s, parameters=p)
    s["formula"]["equations"]["stock"] += "+forbidden(pulse)"
    with pytest.raises(ValueError):
        _propose(c, s)
