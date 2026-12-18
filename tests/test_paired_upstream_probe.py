"""Independent checks of single-edge training replay and its negative controls."""

import json
from copy import deepcopy
from itertools import pairwise

import pytest

from autoformalism.staged_topology import content_hash
from scripts import paired_upstream_probe as run


@pytest.fixture
def system():
    # The indirect x -> memory -> y path must keep the simulated x.
    graph = {
        "variable_types": dict.fromkeys(("x", "y", "memory"), "differential"),
        "initializers": {
            "x": {"mode": "observed_initial", "channel": "x"},
            "y": {"mode": "observed_initial", "channel": "y"},
            "memory": {"mode": "value", "scope": "shared_training"},
        },
        "sources": {"x": ["u"], "memory": ["x"], "y": ["x", "memory"]},
    }
    formula = {
        "equations": {"x": "k*u", "memory": "x", "y": "x+memory"},
        "initializers": {"memory": "0"},
        "parameters": {"k": 0.2},
    }
    fit = {
        "status": "fitted",
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
        "parameters": {"k": 2.0},
        "effective_sources": deepcopy(graph["sources"]),
        "scales": {"x": 1, "y": 1},
        "rk4_substeps": 4,
    }
    train = [
        {
            "trajectory_id": f"train_{i}",
            "time": times,
            "targets": {"x": [i] * len(times), "y": [0] * len(times)},
            "auxiliaries": {"probeSource0": [0] * len(times)},
            "inputs": {"u": times},
            "covariates": {},
        }
        for i, times in enumerate(([0, 0.25, 1], [0, 0.3, 0.7, 1]))
    ]
    return {"graph": graph, "formula": formula}, fit, train


def test_isolates_only_direct_edge_on_each_grid(system):
    original = deepcopy(system)
    result = run.probe(*system, "x", "y")
    assert original == system
    assert result["training_only"] and result["diagnostic_only"]
    assert result["substeps"] == [4, 8]
    assert max(result["maximum_scaled_grid_difference"].values()) < 1e-12
    json.dumps(result, allow_nan=False)
    for i, row in enumerate(system[2]):
        # With u=t, x=i+t². At t=1 the integral of memory is i/2+1/12.
        key = row["trajectory_id"]
        grid = row["time"]
        indirect = i / 2 + 1 / 12
        trap = sum((b - a) * (a * a + b * b) / 2 for a, b in pairwise(grid))
        for label, direct in (
            ("baseline", i + 1 / 3),
            ("interpolated", i + trap),
            ("observed_driver", i),
        ):
            assert len(result[label][key]) == len(grid)
            assert result[label][key][-1] == pytest.approx(indirect + direct)


@pytest.mark.parametrize("source,target", [("x", "x"), ("memory", "y"), ("y", "x")])
def test_refuses_missing_or_unmeasured_edge(system, source, target):
    with pytest.raises(ValueError, match=r"distinct measured|active direct"):
        run.probe(*system, source, target)


def test_requires_unique_training_trajectories(system):
    for bad_id in ("val_1", "test_1", "train_1"):
        system[2][0]["trajectory_id"] = bad_id
        with pytest.raises(ValueError, match="unique train"):
            run.probe(*system, "x", "y")


@pytest.mark.parametrize(
    "bad",
    [
        {"formula_sha256": "stale"},
        {"status": "failed"},
        {"parameters": {"k": float("nan")}},
        {"scales": {"y": 1, "x": 0}},
        {"effective_sources": {}},
        {"rk4_substeps": 3},
    ],
)
def test_refuses_invalid_fit(system, bad):
    spec, fit, train = system
    with pytest.raises(ValueError):
        run.probe(spec, fit | bad, train, "x", "y")


def test_rejects_unverified_observed_driver(system, monkeypatch):
    replay = run.solver._check_grid

    def broken(*args, **kwargs):
        if args[2][0].auxiliaries.get("probeSource1") == (0, 0, 0):
            return {"status": "resolution_unverified"}
        return replay(*args, **kwargs)

    monkeypatch.setattr(run.solver, "_check_grid", broken)
    with pytest.raises(ValueError, match="observed_driver replay failed"):
        run.probe(*system, "x", "y")
