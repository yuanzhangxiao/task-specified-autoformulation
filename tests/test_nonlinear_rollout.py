"""Discrete nonlinear interval bounds against the actual independent RK4 rollout."""

from itertools import product

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from scripts.nonlinear_rollout import prepare


def _event(i, size):
    t = np.linspace(0, 1 + i / 3, size)
    return {
        "trajectory_id": f"train_{i}",
        "time": t.tolist(),
        "inputs": {"u": np.sin(t * 3 + i).tolist()},
        "auxiliaries": {},
        "covariates": {"v": 1 + i},
        "targets": {"y": (2 + 2 * t + i).tolist()},
    }


def _system():
    return {
        "graph": {
            "variable_types": {
                "x": "differential",
                "z": "differential",
                "y": "algebraic",
            },
            "initializers": {
                "x": {"mode": "observed_initial", "channel": "v"},
                "z": {"mode": "map", "state_initials": ["x"], "public_initials": ["y"]},
            },
            "sources": {
                "x": ["x", "z", "u"],
                "z": ["z", "x", "t"],
                "y": ["x", "z", "u"],
            },
        },
        "formula": {
            "equations": {
                "x": "u - exp(k)*x + a * sigmoid(z) * sqrt(max(x,0))",
                "z": "min(x**2,2) - z + sin(t)",
                "y": "tanh(z) / (1 + abs(x)) + softplus(u) + log(1+x**2)",
            },
            "initializers": {"z": "c*state0_x + y"},
            "parameters": {"k": 0.1, "a": 0.3, "c": 0.05},
        },
    }


def _direct(spec, rows, x, substeps):
    m = solver._Rollout(spec["graph"], spec["formula"], ["y"], substeps)
    records = [m.record(r) for r in solver._rows(rows, "train")]
    return [y.ravel() for y, _ in m.run(records, x)]


@pytest.mark.parametrize("substeps", [1, 3, 8])
def test_uneven_grids_nonlinear_latent_and_readout(substeps):
    rows = [_event(0, 5), _event(1, 19)]
    s = _system()
    engine = prepare(s, rows, {"y": 2}, substeps=substeps)
    assert engine.parameters == ["a", "c", "k"]
    lo, hi = [-0.1, 0.02, -0.05], [0.3, 0.08, 0.1]
    lower = engine.lower(lo, hi)
    a, b = engine.enclose(lo, hi)
    assert np.all(np.isinf(b[0, 0, 5:]))
    assert lower > 0
    for params in product(*zip(lo, hi, strict=True)):
        losses = []
        for i, curve in enumerate(_direct(s, rows, params, substeps)):
            assert (a[i, 0, : len(curve)] <= curve).all()
            assert (b[i, 0, : len(curve)] >= curve).all()
            loss = ((curve - np.array(rows[i]["targets"]["y"])) / 2) ** 2
            losses.append(np.mean(loss[1:]))
        assert lower <= np.mean(losses)


def _scalar(expr="-k*y"):
    return {
        "graph": {
            "variable_types": {"y": "differential"},
            "initializers": {"y": {"mode": "value", "scope": "shared_training"}},
            "sources": {"y": ["y"]},
        },
        "formula": {
            "equations": {"y": expr},
            "initializers": {"y": "2"},
            "parameters": {"k": 0.1},
        },
    }


def test_refinement_post_initial_normalization_and_empty_inputs():
    s = _scalar("-k*y**2")
    rows = [_event(0, 9), _event(1, 17)]
    engines = [prepare(s, rows, {"y": 1}, substeps=2, prefix=k) for k in (2, None)]
    curves = _direct(s, rows, [0.1], 2)
    full = []
    for engine in engines:
        exact = 0
        for c, r in zip(curves, rows, strict=True):
            start, end = 1, engine.observed.shape[-1]
            e = c - np.asarray(r["targets"]["y"])
            exact += np.sum(e[start:end] ** 2) / (len(e) - 1) / len(rows)
        levels = [engine.lower([0.1 - w], [0.1 + w]) for w in [0.09, 0.02, 1e-5, 0]]
        assert levels == sorted(levels)
        assert levels[-1] <= exact
        assert levels[-1] == pytest.approx(exact, rel=1e-8)
        full.append(levels[-1])
    assert 0 < full[0] < full[1]


def test_guarded_division_and_extreme_boxes():
    rows = [_event(0, 3)]
    s = _scalar("y/k")
    t = [0, 2e-13, 5e-13]
    rows[0]["time"] = t
    b = prepare(s, rows, {"y": 1})
    for x in [-1e-18, 1e-18, 0]:
        a, c = b.enclose([x], [x])
        actual = _direct(s, rows, [x], 1)[0]
        assert np.isfinite([a, c]).all()
        assert (a <= actual).all() and (actual <= c).all()
    assert b.lower([-1], [1]) == 0
    assert prepare(_scalar("exp(k)*y"), rows, {"y": 1}).lower([0], [1e4]) == 0


def test_keep_earlier_valid_prefix_on_domain_loss():
    rows = [_event(0, 40)]
    s = _scalar("sqrt(y-k)")
    s["graph"]["sources"]["y"].append("t")
    s["formula"]["equations"]["y"] = "sqrt(y-k*t)"
    b = prepare(s, rows, {"y": 1})
    a, c = b.enclose([4.0], [5.0])
    assert np.isfinite(a[0, 0, 1])
    assert np.isneginf(a[0, 0, -1]) and np.isposinf(c[0, 0, -1])
    assert b.lower([4.0], [5.0]) > 0


def test_pure_constant_readout_without_a_state_or_parameters():
    s = {
        "graph": {
            "variable_types": {"y": "algebraic"},
            "sources": {"y": []},
            "initializers": {},
        },
        "formula": {"equations": {"y": "3"}, "parameters": {}, "initializers": {}},
    }
    a, b = prepare(s, [_event(0, 3), _event(1, 5)], {"y": 1}).enclose([], [])
    assert np.all(a[1] == 3) and np.all(b[0, 0, :3] == 3)


def test_reject_unsafe_text_malformed_scope_and_mixed_splits():
    r = [_event(0, 3)]
    s = _scalar()
    model = prepare(s, r, {"y": 1})
    for lo, hi in [([1], [0]), ([], []), ([np.nan], [1])]:
        with pytest.raises(ValueError, match="interval"):
            model.lower(lo, hi)
    for kwargs in [{"prefix": 0}, {"substeps": False}]:
        with pytest.raises(ValueError):
            prepare(s, r, {"y": 1}, **kwargs)
    with pytest.raises(ValueError):
        prepare(_scalar("k*y.__class__"), r, {"y": 1})
    s["graph"]["initializers"]["y"]["scope"] = "trajectory"
    with pytest.raises(ValueError, match="scope"):
        prepare(s, r, {"y": 1})
    r[0]["trajectory_id"] = "test_0"
    with pytest.raises(ValueError, match="train"):
        prepare(_scalar(), r, {"y": 1})
