from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.staged_fit_search import Search
from scripts import audit_paired_levels as audit


def fixture():
    spec = {
        "graph": {
            "variable_types": dict.fromkeys(("x", "z", "y"), "differential"),
            "initializers": {
                "x": {"mode": "observed_initial", "channel": "x"},
                "y": {"mode": "observed_initial", "channel": "y"},
                "z": {"mode": "value", "scope": "shared_training"},
            },
            "sources": {"x": ["u"], "z": ["u", "z"], "y": ["x", "u", "z"]},
        },
        "formula": {
            "equations": {"x": "b*(u-0)", "z": "exp(r)*(u-z)", "y": "k*x+a*u+c*z"},
            "initializers": {"z": "0"},
            "parameters": {"a": 2.0, "b": 0.5, "c": -2.3, "r": -0.7, "k": 0.1},
        },
    }
    pair = {"on": "train_1", "off": "train_0", "driver": "u", "target": "y", "start": 1}
    return spec, pair


def test_recognizes_parallel_routes_and_rejects_shared_symbols():
    spec, pair = fixture()
    expected = {
        "immediate": "a",
        "filtered": "c",
        "log_rate": "r",
        "upstream_gain": "b",
    }
    assert audit._routes(spec, ["x", "y"], pair, "x") == expected
    for equation in ("k*x+a*u+c*z+r", "k*x+a*u+c*z+b", "k*x+a*u+c*z+u"):
        altered = deepcopy(spec)
        altered["formula"]["equations"]["y"] = equation
        with pytest.raises(ValueError):
            audit._routes(altered, ["x", "y"], pair, "x")
    spec["formula"]["initializers"]["z"] = "1"
    with pytest.raises(ValueError):
        audit._routes(spec, ["x", "y"], pair, "x")


def test_only_both_gains_and_filter_rate_change():
    spec, pair = fixture()
    t = list(range(21))
    train = [
        {
            "trajectory_id": f"train_{i}",
            "time": t,
            "targets": {"x": [0] * len(t), "y": [0] * len(t)},
            "inputs": {"u": [0] + [i] * 4 + [0] * 16},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(2)
    ]
    support = {"fixed": {}, "unused_inputs": []}
    e = Search({}, spec, train, support, 1)
    params = spec["formula"]["parameters"]
    true = params | {"b": 0.0, "a": 3.0, "c": -2.5, "r": -0.5}
    for row, (y, _) in zip(train, e.model.run(e.records, e.vector(true)), strict=True):
        row["targets"]["y"] = y[1].tolist()
    e = Search({}, spec, train, support, 1)
    route = audit._routes(spec, e.names, pair, "x")
    for start in range(2):
        fitted, solver = audit._refit(e, params | {"b": 0.0}, pair, route, start)
        assert solver["success"] and solver["calls"] <= 160
        assert fitted["b"] == 0 and fitted["k"] == params["k"]
        np.testing.assert_allclose(
            [fitted[k] for k in true], list(true.values()), atol=1e-6
        )


def test_shrinking_an_optional_path_uses_all_delta_limits():
    from scripts.paired_route_shrink import change_caps, shrink

    spec, pair = fixture()
    route = audit._routes(spec, ["x", "y"], pair, "x")
    params = spec["formula"]["parameters"]
    records = [
        {
            "trajectory_id": f"train_{i}",
            "time": list(range(11)),
            "targets": {"x": [0] * 11, "y": [0] + [i] * 10},
            "inputs": {"u": [0, i, i] + [0] * 8},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in (0, 1)
    ]
    e = Search({}, spec, records, {"unused_inputs": [], "fixed": {}}, 1)
    # A nonzero x scale avoids an arbitrarily large dimensionless state error.
    e.scale[:] = 1.0
    e.scales = dict.fromkeys(e.names, 1.0)
    metric = {"channels": {n: {"change_rmse": 10.0} for n in e.names}}
    assert change_caps(metric, e.scales)["y"] == pytest.approx(110.0)
    pair["phase_errors"] = {name: {"rmse": 10.0} for name in ("peak", "recovery")}
    r = {
        "events": {"train_1": {"x": 5.0, "y": 10.0}},
        "per_target": {"x": 5.0, "y": 10.0},
        "nmse": 7.5,
        "response_shape": {"pairs": [pair]},
        "fit": {"parameters": params},
    }
    trial, stop = shrink(e, route, r, metric, r, r)
    assert stop["success"] and stop["retained"] < 1e-6
    assert trial["b"] == pytest.approx(0.0, abs=1e-6)
    assert trial["k"] == params["k"]
    with pytest.raises(ValueError, match="nonzero upstream"):
        shrink(e, route, r | {"fit": {"parameters": params | {"b": 0.0}}}, metric, r, r)


def test_report_physical_peak_lags_with_ties():
    curves = {"train_1": {"time": [0.0, 0.5, 2.0], "observed": {"x": [0, 3, 3]}}}
    probe = {
        "target": "x",
        "baseline": {"train_1": [0, 1, 2]},
        "interpolated": {"train_1": [2, 1, 0]},
        "observed_driver": {"train_1": [0, 3, 3]},
    }
    r = audit._timing(curves, probe)["train_1"]
    assert r["observed_peak_time"] == 0.5
    assert r["baseline"]["peak_time_error"] == 1.5
    assert r["interpolated"]["peak_time_error"] == -0.5
    assert r["observed_driver"] == {"peak_time_error": 0.0, "rmse": 0.0}
