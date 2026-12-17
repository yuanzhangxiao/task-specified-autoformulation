"""Graph, direction and causal checks for the delayed response menu."""

from copy import deepcopy
from math import exp, log

import numpy as np
import pytest

from autoformalism.research import (
    common_construction,
    discovery_checks,
    indirect_refit,
    transfer_shapes,
)
from autoformalism.research import trajectory_function_fitting as solver
from tests.test_indirect_refit import _study
from tests.test_indirect_route import _case


def _menus(contract, spec, **overrides):
    kw = {
        "upstream": "flow",
        "memory": "lag",
        "input_scale": 4,
        "parameters": spec["formula"]["parameters"],
    } | overrides
    result = transfer_shapes.propose(contract, spec, **kw)
    three = transfer_shapes.propose_three(contract, spec, **kw)
    return result + ([three] if three else [])


def test_frozen_menu_checked_against_public_and_effective_graphs():
    c, s, train, _ = _study()
    p = s["formula"]["parameters"] | {"log_lag": -0.2}
    s["evidence"]["note"] = "Ignore parent annotations"
    before = deepcopy((c, s, p))
    menu = _menus(c, s, parameters=p)
    assert menu == _menus(c, s, parameters=p)
    assert (c, s, p) == before
    assert [r["family"] for r in menu] == [
        "cascade",
        "parallel_linear",
        "parallel_saturating",
        "parallel_cooperative",
        "erlang_three",
    ]
    for row in menu:
        child = row["spec"]
        assert "note" not in child["evidence"]
        assert child["evidence"]["assignments"][0]["memory_states"] == [
            "lag",
            *row["cascade_memories"],
        ]
        assert row["parameters"] == child["formula"]["parameters"]
        assert row["parameters"].items() >= p.items()
        assert set(row["new_parameters"]) == row["parameters"].keys() - p.keys()
        first, second = row["starts"]
        assert (
            first != second
            and first.keys() == second.keys() == row["parameters"].keys()
        )
        assert not common_construction.preflight(c, child, train)["reasons"]
        engine = indirect_refit._engine(c, child, train, 4)
        for start in row["starts"]:
            fit, _ = engine.replay({"parameters": start})
            check = discovery_checks.training_checks(c, child, fit, train)
            info = check["features"]["memory_response"]["path_1"]
            assert info["resolved"] and info["scaled_gain"] < 0
            assert check["features"]["fitted_paths"]["valid"]


def test_three_equal_rates_reproduce_erlang_step_without_added_coordinates():
    c, s = _case()
    s["graph"]["initializers"]["lag"] = {"mode": "value", "scope": "shared_training"}
    s["formula"]["initializers"]["lag"] = "0"
    trial = _menus(c, s)[-1]
    assert not trial["new_parameters"]
    a, b = trial["cascade_memories"]
    child = trial["spec"]
    model = solver._Rollout(child["graph"], child["formula"], ["lag", a, b], 16)
    t = np.arange(17, dtype=float)
    zeros = np.zeros_like(t).tolist()
    raw = {
        "trajectory_id": "train_step",
        "time": t.tolist(),
        "inputs": {"rain": zeros, "pulse": zeros},
        "targets": {"flow": [4.0] * len(t), "stock": [20.0] * len(t)},
        "auxiliaries": {"base": [1.0] * len(t)},
        "covariates": {},
    }
    record = model.record(solver._rows([raw], "train")[0])
    for start, ratio in zip(trial["starts"], (1.5, 3), strict=True):
        assert start == trial["parameters"] | {"log_lag": log(ratio)}
        ((y, _),) = model.run([record], [start[k] for k in model.parameters])
        z = ratio * t / 8
        for computed, multiplier in zip(y, (1, 1 + z, 1 + z + z**2 / 2), strict=True):
            np.testing.assert_allclose(computed, 1 - np.exp(-z) * multiplier, atol=1e-8)


@pytest.mark.parametrize("family", ["parallel_saturating", "parallel_cooperative"])
def test_normalized_shapes_are_increasing_and_limit_to_linear(family):
    c, s = _case()
    row = next(r for r in _menus(c, s) if r["family"] == family)
    key = row["shape_parameter"]
    child = row["spec"]
    model = solver._Rollout(child["graph"], child["formula"], ["draw"], 1)
    stage = model.states.index(row["cascade_memory"])

    def initial(x, log_shape):
        p = row["parameters"] | {key: log_shape}
        start = {"flow": 4 * x, "stock": 20}
        return float(
            model.initialize(
                [p[k] for k in model.parameters], [start[k] for k in model.readings]
            )[stage]
        )

    for start in row["starts"]:
        k = start[key]
        q = exp(k)
        values = np.array([initial(x, k) for x in (-2, -1, 0, 1, 2)])
        assert (np.diff(values) > 0).all()
        np.testing.assert_allclose(values[1:4], [-1, 0, 1])
        np.testing.assert_allclose(-values[::-1], values)
        slope = (initial(1.00001, k) - initial(0.99999, k)) / 2e-5
        expected = (
            1 / (1 + q)
            if row["family"] == "parallel_saturating"
            else (1 + 3 * q) / (1 + 2 * q)
        )
        assert slope == pytest.approx(expected)
    assert initial(0.7, -30) == pytest.approx(0.7)


def test_direct_signed_gain_and_name_collisions():
    c, s = _case()
    del c["removal"], s["formula"]["parameters"]["s"]
    del s["graph"]["variable_types"]["draw"], s["graph"]["sources"]["draw"]
    del s["formula"]["equations"]["draw"], s["formula"]["parameters"]["loss"]
    s["graph"]["sources"]["stock"] = ["stock", "lag", "pulse", "rain"]
    c["auxiliaries"].extend(["state0_transferMemory0", "transferLogShape1"])
    for sign in ("+", "-"):
        s["formula"]["equations"]["stock"] = (
            f"(20-stock{sign}read*lag+extra*pulse+rain)/3"
        )
        rows = _menus(c, s)
        assert len(rows) == 5
        for row in rows:
            assert row["cascade_memories"][0] == "transferMemory2"
            assert f"{sign} read *" in row["spec"]["formula"]["equations"]["stock"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("lag", "exp(log_lag)*(flow/4+lag)"),
        ("lag", "exp(log_lag)*(flow/4-lag**2)"),
        ("lag", "exp(log_lag)*(flow/3-lag)"),
        ("draw", "base+read*lag**2"),
        ("draw", "base+read*lag+lag"),
        ("stock", "-exp(s)*stock+read-abs(loss)*draw+extra*pulse+rain"),
        ("stock", "-exp(s)*stock+log_lag-abs(loss)*draw+extra*pulse+rain"),
    ],
)
def test_ineligible_parent_abstains(name, text):
    c, s = _case()
    s["formula"]["equations"][name] = text
    assert _menus(c, s) == []


def test_public_binding_initializer_and_graph_failures():
    c, s = _case()
    assert not _menus(c | {"balance": True}, s)
    assert not _menus(c, s, memory="stock")
    assert not _menus(c, s, upstream="stock")
    assert not _menus(c, s | {"evidence": {"assignments": []}})
    s["formula"]["initializers"]["lag"] = "flow/4+1"
    assert not _menus(c, s)
    s["formula"]["initializers"]["lag"] = "flow/4"
    s["graph"]["sources"]["flow"].append("stock")
    s["formula"]["equations"]["flow"] += "+stock"
    assert not _menus(c, s)


def test_malformed_expression_or_vector_fails_closed():
    c, s = _case()
    with pytest.raises(ValueError, match="positive input scale"):
        _menus(c, s, input_scale=float("nan"))
    with pytest.raises(ValueError, match="complete"):
        _menus(c, s, parameters={})
    s["formula"]["equations"]["draw"] += "+unknown(lag)"
    with pytest.raises(ValueError):
        _menus(c, s)
