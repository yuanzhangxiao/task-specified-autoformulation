"""Tests for conditional disposal repairs, feasibility, and reporting guards."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import cascade_disposal as m
from scripts import fit_cascade_disposal as runner


def spec():
    return {
        "graph": {
            "variable_types": {
                "U": "algebraic",
                "autoM0": "differential",
                "Gp": "differential",
            },
            "sources": {
                "U": ["Gt", "Gp", "Uii", "autoM0", "EGP"],
                "Gp": ["autoM0"],
                "autoM0": ["I", "autoM0"],
            },
            "initializers": {},
        },
        "formula": {
            "equations": {
                "U": "Uii+b*autoM0+Gp+EGP+Gt",
                "autoM0": "r*(I-autoM0)",
                "Gp": "-autoM0",
            },
            "initializers": {"autoM0": "I"},
            "parameters": {"r": 1, "b": 2},
        },
        "evidence": {
            "assignments": [
                {
                    "requirement_id": "delayed_insulin_action",
                    "memory_states": ["autoM0"],
                }
            ],
            "offsets": {"U": "Uii"},
            "memory_drivers": {"autoM0": "I"},
        },
    }


@pytest.mark.parametrize(
    "family", ["replace", "add", "lag_only", "plasma", "tissue", "both"]
)
def test_no_feedback_or_parent_mutation(family):
    parent = spec()
    child = m.revise(parent, family)
    assert parent == spec()
    assert child["formula"]["initializers"][m.STATE] == "I/100"
    assert child["graph"]["sources"][m.STATE] == ["I", m.STATE]
    assert child["formula"]["equations"]["Gp"] == "-autoM0"
    assert child["graph"]["sources"]["Gp"] == ["autoM0"]
    assert m.STATE in child["graph"]["sources"]["U"]
    assert ("autoM0" in child["graph"]["sources"]["U"]) == (family == "add")
    assert ("b" in child["formula"]["parameters"]) == (family in ("replace", "add"))


def test_unverified_form_or_feedback_rejected():
    p = spec()
    with pytest.raises(ValueError, match="normalization"):
        m.revise(p, "shared_product")
    with pytest.raises(ValueError, match="Unknown"):
        m.revise(p, "foo")
    p["graph"]["sources"]["Gp"].append("U")
    with pytest.raises(ValueError, match="graph"):
        m.revise(p, "add")


def test_ball_and_floor_tradeoff():
    a = np.ones((4, 1))
    y = np.array([0.0, 0.0, 4.0, 4.0])
    c = np.array([[1.0]])
    d = np.array([0.0])
    x, n = m.solve(a, y, c, d, np.array([1.0, 12.0]))
    assert n >= 1
    np.testing.assert_allclose(x, [1.0], atol=1e-7)
    assert m.solve(a, y, c, d, np.array([9.0, 9.0]))[1] == 0
    with pytest.raises(ArithmeticError):
        m.solve(a, y, c, d, np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        m.solve(a, y, c, d, np.array([-1.0, 25.0]))


def test_budgets_use_parent_not_child_and_skip_initial():
    channels = {"Gp": 1.0, "I": 1.0, "U": 1.0}
    p = {
        "trajectory_id": "train_001",
        "time": [0, 1],
        "observed": {k: [0.0, 0.0] for k in channels},
        "predicted": {k: [100.0, 1.0] for k in channels},
    }
    q = deepcopy(p)
    q["predicted"]["U"] = [20.0, 100.0]
    np.testing.assert_allclose(runner.budgets([p], [q], channels), [1.3])
    q["trajectory_id"] = "train_002"
    with pytest.raises(ValueError, match="Different"):
        runner.budgets([p], [q], channels)


def test_display_does_not_waive_gate():
    control = {"profile": [{"unrestricted_nmse": 0.04}]}
    base = {"issues": [], "nmse": 0.02, "per_target": {"U": 0.01}}
    results = {
        "original": dict.fromkeys(runner.STARTS, control),
        "add": {k: {"review": deepcopy(base)} for k in runner.STARTS},
    }
    assert runner.choose(results) == "add"
    other = results["add"]["Cascade B"]["review"]
    other["nmse"] = 0.025
    assert runner.choose(results) is None
    assert runner.choose(results, require_agreement=False) == "add"
    other["issues"].append("local direction unresolved")
    assert runner.choose(results, require_agreement=False) is None


def test_positive_gain_grammar():
    ca = pytest.importorskip("casadi")
    from scripts.check_disposal_product import positive_sum

    x, y = ca.SX.sym("x"), ca.SX.sym("y")
    assert positive_sum(ca, 2 * x / 100 + y * 3)
    for expr in (0 * x, x - y, x * y, 1 / x, -2 * x, x + 1, ca.if_else(x > 0, x, y)):
        assert not positive_sum(ca, expr)


def test_delayed_gain_uses_assigned_memory_and_rejects_shortcut():
    from types import SimpleNamespace

    from scripts.check_disposal_product import gain_weights

    ca = pytest.importorskip("casadi")
    flow = SimpleNamespace(
        ca=ca,
        states=["I", "H", "G"],
        forcings=["A"],
        targets=["U"],
        parameters=["rate"],
        step=lambda x, p, u, r, t: x + t * ca.vertcat(0, p[0] * (x[0] - x[1]), 0),
        observe=lambda x, p, u: ca.vertcat(x[1] * (x[2] / 2 + u[0])),
    )
    assert gain_weights(flow, {"rate": 2}, "I", "U", "H") == {"G": 1.0, "A": 2.0}
    with pytest.raises(ValueError):
        gain_weights(flow, {"rate": 2}, "I", "U", "G")
    flow.observe = lambda x, p, u: ca.vertcat(x[0] + x[1] * u[0])
    with pytest.raises(ValueError, match="isolated"):
        gain_weights(flow, {"rate": 2}, "I", "U", "H")


def test_glucose_recovery_targets_largest_absolute_regression():
    from scripts.refit_cascade_glucose import BLOCK, controls, worst_event

    assert controls("event_with_rate") == ("event", BLOCK | {"autoM0r"})
    assert controls("tail") == ("tail", BLOCK)
    with pytest.raises(ValueError):
        controls("bad")

    def row(i, v):
        return {
            "trajectory_id": f"train_{i}",
            "observed": {"Gp": [0, 0]},
            "predicted": {"Gp": [0, v]},
        }

    old = [row(1, 0.01), row(2, 1)]
    new = [row(1, 0.5), row(2, 2)]
    assert worst_event(old, new, {"Gp": 1}) == 1
    with pytest.raises(ValueError):
        worst_event(old, new[::-1], {"Gp": 1})
    with pytest.raises(ValueError):
        worst_event(new, old, {"Gp": 1})
