"""Input-only predictions, independent solver agreement and immutable receipts."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import predict, search
from scripts.orion_cycles import search as base

pytest.importorskip("casadi")


def fixture():
    point = base.initial(False, 1, None)
    info = {
        "input": "drive",
        "target": "measured",
        "orientation": [1, -1],
        "scales": {
            "time": 2.0,
            "input_origin": 0.5,
            "input": 1.5,
            "output_origin": -1.0,
            "output": 3.0,
        },
    }
    curve = {
        "time": [2.0, 2.1, 2.2, 2.3, 3.0, 3.4],
        "inputs": {"drive": [1, 1, 1, 0, 0, 0.5]},
        "initial": {"measured": -0.1},
        "covariates": {},
        "auxiliaries": {},
    }
    return search.export(info, [*point.tolist(), 0.2], ["activation/xv"]), curve


def test_forecast_strict_schema_domain_and_independent_integration(monkeypatch):
    graph, r = fixture()
    y = predict.forecast(graph, r)
    assert len(y["predicted"]) == len(r["time"]) and y["predicted"][0] == -0.1
    assert y["gap"] < 1e-5 and not y["review"]
    assert np.ptp(y["predicted"]) > 0
    with pytest.raises(ValueError, match="exact"):
        predict.forecast(graph, r | {"targets": {"measured": [13]}})
    for change in [
        {"terms": ["readout/Q"]},
        {"parameters": {}},
        {"equations": {}},
        {"parameters": graph["parameters"] | {"activation/xv": 9.0}},
    ]:
        with pytest.raises(ValueError):
            predict.forecast(graph | change, r)

    def crash(*args):
        raise ArithmeticError("no convergence")

    monkeypatch.setattr(predict, "integrate", crash)
    assert predict.forecast(graph, r) == {"failure": "no convergence"}


def test_request_identity_and_resume(tmp_path, monkeypatch):
    model, r = fixture()
    d = tmp_path / "pred"
    conf = {"assign": {"full": []}}
    e = predict.requests(conf, [], [r])
    with pytest.raises(ValueError):
        predict.requests({"assign": {"single-0": ["id"]}}, [], [r])
    with pytest.raises(ValueError):
        predict.requests(conf, [], [r | {"extra": 0}])
    monkeypatch.setattr(
        predict, "_setup", lambda *a: ({"scope": "test"}, {"full": {"one": model}}, e)
    )
    pack, trained = tmp_path / "public", tmp_path / "training"
    first = predict.issue(d, trained, pack, 1)
    monkeypatch.setattr(predict, "forecast", lambda *a: pytest.fail("already issued"))
    assert predict.issue(d, trained, pack, 1) == first
    assert predict.locked(d, trained, pack)[0] == first
    r["initial"]["measured"] = 1
    with pytest.raises(ValueError, match="receipt"):
        predict.locked(d, trained, pack)
