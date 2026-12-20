"""Check active dependencies against numeric dynamics and exact ramp responses."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import pipeline, ports
from scripts.forecast_all import reference
from scripts.orion_unified.balance import describe


def _seal(row):
    return row | {"artifact_sha256": content_hash(row)}


def _balance(measured=False):
    names = ["push", "hold"]
    aux = ["first", "second"] if measured else []
    d = {
        "target": "height",
        "drivers": names,
        "aux": aux,
        "levels": {k: [2.0, 3.0] for k in [*names, *aux, "height"]},
        "duration": 4.0,
    }
    graph = (
        ports.Graph((0, 1), (), (), 2, 3, "linear")
        if measured
        else ports.Graph((0, 1), (0, 1), (0, 1), None, None, "depletion", True)
    )
    p = dict.fromkeys(graph.parameters(), 0.25)
    p["drive0"] = 0.0
    if not measured:
        p.update(source1=0.0, exchange0=0.0)
    trial = {"p": p, "graph": graph.record(), "checked_steps": 4, "id": 1, "issues": []}
    return _seal(
        {
            "training_only": True,
            "method": content_hash(pipeline.identity()),
            "scientific_status": "unresolved",
            "status": "graph",
            "projection": {
                "contract": {
                    "target": "height",
                    "drivers": names,
                    "auxiliaries": aux,
                    "family": "balance",
                }
            },
            "models": {"selected": 1},
            "search": _seal(
                {"design": d, "roster": [{"failure": "skipped"}, trial], "selected": 1}
            ),
        }
    )


@pytest.mark.parametrize("measured", [True, False])
def test_balance_direct_dependencies_match_perturbed_rhs(measured):
    model = _balance(measured)
    desc = describe("balance", model)
    assert desc == json.loads(json.dumps(desc, allow_nan=False))
    assert desc["graph_scope"] == "structural"
    trial = model["search"]["roster"][1]
    g = ports.Graph.restore(trial["graph"])
    state = ["height", "@source", "@exchange"]
    controls = desc["parameters"]["channels"]
    z = np.array([0.6, 0.2, -0.7] + [0.3] * len(controls))

    def rhs(v):
        return ports.rhs(g, trial["p"], v[:3], v[3:])

    expected = {}
    for i, k in enumerate(state[:1] if measured else state):
        expected[k] = sorted(
            name
            for name, d in zip(state + controls, np.eye(len(z)), strict=True)
            if abs(rhs(z + d * 1e-6)[i] - rhs(z)[i]) > 1e-10
        )
    assert desc["dependencies"] == expected
    assert set(desc["initials"]) == expected.keys()
    assert "push" not in expected["height"]
    if not measured:
        assert "push" in expected["@source"]
        assert desc["initials"]["@exchange"] == trial["p"]["exchange_start"]


def test_altered_balance_trial_or_choice_rejected():
    m = _balance()
    m["models"]["selected"] = 0
    with pytest.raises(ValueError):
        describe("balance", m)
    no_trial = deepcopy(m)
    del no_trial["artifact_sha256"]
    with pytest.raises(ValueError, match="index"):
        describe("balance", _seal(no_trial))


def _reference():
    return {
        "design": {
            "roles": [
                ["inputs", "drive", 2.0, 3.0],
                ["initial", "level", 1.0, 2.0],
                ["auxiliaries", "wind", 0.0, 1.0],
                ["covariates", "area", 3.0, 1.0],
            ],
            "constant": ["stationary"],
            "tau": [1.0, 3.0],
        },
        "outputs": {
            "level": {
                "columns": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                "coefficients": [1.0, 2.0, 0.0, 0.0, 3.0, 0.0, 7.0, 0.0, 0.0, 0.0],
            },
            "gauge": {"columns": [0, 2, 3], "coefficients": [0.0, 1.0, -1.0]},
        },
    }


def test_active_filter_columns_starts_and_replay():
    model = _reference()
    desc = describe("response_reference", model)
    assert desc == json.loads(json.dumps(desc, allow_nan=False))
    paths = desc["dependencies"]
    assert paths["gauge"] == ["@filter:2", "@filter:3", "@start:gauge"]
    assert paths["@filter:2"] == ["@filter:2", "@start:level"]
    assert paths["@start:level"] == []
    assert paths["@filter:4"] == ["@filter:4", "area"]
    assert paths["@filter:6"] == ["@filter:6", "drive"]
    assert not {"@filter:5", "@filter:7", "@filter:8", "@filter:9"} & paths.keys()
    assert desc["initials"]["@filter:0"] == 0.0
    t = np.array([0.0, 0.1, 0.7, 1.4])
    req = {
        "time": t.tolist(),
        "initial": {"level": 5.0, "gauge": -2.0},
        "inputs": {"drive": (2.0 + 3.0 * t).tolist()},
        "auxiliaries": {"wind": (1.0 + t).tolist()},
        "covariates": {"area": 4.0},
    }
    actual = reference.predict(model, req)
    # Analytic first-order response to a unit constant or unit ramp.
    step = 1.0 - np.exp(-t)
    ramp = t - step
    basis = {
        "@filter:0": step,
        "@filter:1": ramp,
        "@filter:2": 2.0 * step,
        "@filter:3": step + ramp,
        "@filter:4": step,
        "@filter:6": t - 3.0 * (1.0 - np.exp(-t / 3.0)),
    }
    for name, gains in desc["parameters"]["weights"].items():
        response = req["initial"][name] + sum(c * basis[k] for k, c in gains.items())
        assert actual[name] == pytest.approx(response, abs=1e-12)


@pytest.mark.parametrize("col", [-1, 10, True, 0])
def test_unknown_or_repeated_filter_rejected(col):
    m = _reference()
    m["outputs"]["gauge"]["columns"][1] = col
    with pytest.raises(ValueError):
        describe("response_reference", m)
