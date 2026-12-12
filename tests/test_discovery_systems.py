"""Discover a mixed dynamical and algebraic system from renamed public roles."""

import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research.discovery_systems import _rank, _Term, generate
from autoformalism.research.trajectory_function_fitting import (
    _Rollout,
    _rows,
    validate_formula,
)


def _problem():
    # The external input deliberately occupies a plausible generated name.
    contract = {
        "targets": ["inventory", "activity", "total"],
        "external_inputs": ["autoM0", "stimulus"],
        "auxiliaries": ["background"],
        "required_paths": [
            {
                "source": "autoM0",
                "target": "inventory",
                "kind": "path",
                "requirement_id": "supply",
            },
            {
                "source": "activity",
                "target": "total",
                "kind": "delayed_path",
                "requirement_id": "response",
            },
            {
                "source": "background",
                "target": "total",
                "kind": "path",
                "requirement_id": "composition_background_total",
            },
        ],
    }
    rows = []
    time = np.linspace(0, 8, 65)
    for i in range(6):
        u = np.zeros_like(time) if i < 2 else 1 - np.cos(i * time)
        v = np.zeros_like(time) if i < 2 else 1 + np.sin((i + 1) * time)
        # Independent linear ODE solver, with the third state hidden.
        _, states, _ = lsim(
            (
                np.array([[-1, 0, 0], [0.2, -1, 0], [0, 1, -1]]),
                np.array([[1, 0], [0, 1], [0, 0]]),
                np.eye(3),
                np.zeros((3, 2)),
            ),
            np.column_stack([u, v]),
            time,
        )
        inventory, activity, delayed = states.T
        baseline = 2 + np.sin((i + 1) * time) + 0.5 * i
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time.tolist(),
                "targets": {
                    "inventory": (1 + inventory).tolist(),
                    "activity": (3 + activity).tolist(),
                    "total": (baseline + 4 + delayed).tolist(),
                },
                "inputs": {"autoM0": u.tolist(), "stimulus": v.tolist()},
                "auxiliaries": {"background": baseline.tolist()},
                "covariates": {},
            }
        )
    return contract, rows


def test_renamed_paths_are_preserved_with_deterministic_budget_and_unique_equations():
    contract, rows = _problem()
    models = generate(contract, rows, 12)
    assert models == generate(contract, rows[::-1], 12)
    assert models[:2] == generate(contract, rows, 2)
    assert 2 <= len(models) <= 12
    assert len(
        {json.dumps(m["formula"]["equations"], sort_keys=True) for m in models}
    ) == len(models)
    json.dumps(models, allow_nan=False)
    assert {"direct", "filtered"} == {m["family"].split("-")[0] for m in models}
    for model in models:
        graph, formula, evidence = model["graph"], model["formula"], model["evidence"]
        assert validate_formula(graph, formula) == formula
        assert evidence["offsets"] == {"total": "background"}
        assert evidence["quiet_levels"]["activity"] == pytest.approx(3)
        assert set(evidence["screen_by_target"]) == set(contract["targets"])
        assert all(s["screened"] > 0 for s in evidence["screen_by_target"].values())
        assert graph["variable_types"]["total"] == "algebraic"
        assert "total" not in graph["initializers"]
        for target in ["inventory", "activity"]:
            assert graph["variable_types"][target] == "differential"
            assert graph["initializers"][target] == {
                "mode": "observed_initial",
                "channel": target,
            }
        (binding,) = evidence["assignments"]
        assert binding["requirement_id"] == "response"
        (memory,) = binding["memory_states"]
        assert evidence["memory_drivers"][memory] == "activity"
        assert {"background", memory} <= set(graph["sources"]["total"])
        assert "activity" not in graph["sources"]["total"]
        assert "autoM0" not in graph["variable_types"]
        for state, driver in evidence["memory_drivers"].items():
            assert set(graph["sources"][state]) == {state, driver}
            assert graph["initializers"][state]["public_initials"] == [driver]
        if model["family"].startswith("filtered"):
            (source,) = [
                s for s, d in evidence["memory_drivers"].items() if d == "autoM0"
            ]
            assert "autoM0" not in graph["sources"]["inventory"]
        else:
            source = "autoM0"
        assert source in graph["sources"]["inventory"]


def test_initial_formula_starts_reconstruct_rate_and_level_without_target_leakage():
    contract, rows = _problem()
    models = generate(contract, rows, 12)
    # Activity requires both inventory and stimulus. Test a family with room
    # for both, before any optimization of the joint trajectory.
    model = next(m for m in models if m["family"] == "direct-2-extra-zero-linear")
    solver = _Rollout(model["graph"], model["formula"], contract["targets"], 2)
    params = [model["formula"]["parameters"][p] for p in solver.parameters]
    records = [solver.record(row) for row in _rows(rows, "train")]
    forecasts = solver.run(records, params)
    for (values, _), row in zip(forecasts, rows, strict=True):
        for pred, key in zip(values, contract["targets"], strict=True):
            assert pred == pytest.approx(row["targets"][key], abs=0.05)
    altered = deepcopy(rows[-1])
    for target, y in altered["targets"].items():
        y[1:] = [123.0] * (len(y) - 1)
        if target == "total":
            y[0] = -999.0
    new = solver.record(_rows([altered], "train")[0])
    changed, _ = solver.run([new], params)[0]
    np.testing.assert_array_equal(changed, forecasts[-1][0])
    # A change to the supplied additive component is transmitted immediately.
    altered["auxiliaries"]["background"][7] += 0.75
    new = solver.record(_rows([altered], "train")[0])
    shifted, _ = solver.run([new], params)[0]
    diff = np.zeros_like(shifted)
    diff[2, 7] = 0.75
    np.testing.assert_allclose(shifted - changed, diff, atol=1e-12)


def test_rate_proxy_distinguishes_delayed_response_from_instantaneous_readout():
    # Initial and final one-sided slopes agree with the interior slopes on
    # each trajectory. The two events have different slopes and both see
    # the same affine dependence on the driver, with relaxation time 2.
    times = np.array([[0, 1, 2, 3], [0, 0.5, 2, 3]])
    slopes = np.array([[1], [-0.5]])
    dynamic = 4 + slopes * times
    driver = dynamic + 2 * slopes
    terms = {"u": _Term("u", driver)}
    readout = 1 + 0.5 * driver
    for y, wanted in [(dynamic, 2), (readout, 0)]:
        best, attempts = _rank(y, times, terms, ["u"], 0, [0, 1, 2], None, False)
        assert attempts == 3 and best.tau == wanted
        assert best.loss < 1e-20


def test_reject_invalid_public_inputs_and_missing_evidence():
    contract, rows = _problem()
    with pytest.raises(ValueError, match="train"):
        generate(contract, [rows[0] | {"trajectory_id": "val_000"}], 2)
    with pytest.raises(ValueError, match="limit"):
        generate(contract, rows, 0)
    with pytest.raises(ValueError, match="roles"):
        generate(contract | {"targets": ["inventory"]}, rows, 2)
    with pytest.raises(ValueError, match="paths"):
        generate(contract | {"required_paths": []}, rows, 2)
    # Identical required sources cannot identify a gain, even if other inputs vary.
    for row in rows:
        row["inputs"]["autoM0"] = [1.0] * len(row["time"])
    assert generate(contract, rows, 2) == []
