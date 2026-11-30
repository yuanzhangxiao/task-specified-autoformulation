"""Check actual compiled children, their nesting, and public admission failures."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.expressions import (
    PiecewiseLinearForcing,
    ValidationContext,
    compile_candidate,
)
from autoformalism.research.equilibrium_candidates import materialize_nominated
from autoformalism.research.equilibrium_graph import graph_from_candidate
from autoformalism.research.equilibrium_nomination import nominate_equations
from autoformalism.schemas import CandidateModel


def case(floor=None):
    drive = "u" if floor is None else f"max({floor}, u)"
    candidate = {
        "candidate_id": "example",
        "parent_candidate_id": None,
        "states": [{"name": "x", "kind": "observed", "unit": "kg"}],
        "equations": [{"lhs": "dx/dt", "rhs": f"({drive}-x)/tau"}],
        "initial_conditions": [{"state": "x", "scope": "global", "expression": "x"}],
        "observation_mappings": [{"channel": "x", "expression": "x"}],
        "parameters": [{"name": "tau", "scope": "global", "role": "time_constant"}],
    }
    metadata = {
        "nonnegative_channels": ["x", "u"],
        "available_sources": ["u"],
        "initialization_sources": ["u"],
    }
    graph = graph_from_candidate(candidate, **metadata)
    events = []
    for i in range(2):
        events.append(
            {
                "trajectory_id": f"train_{i}",
                "time": list(range(7)),
                "rest": True,
                "observed": {
                    "x": [10] * 7 if not i else [10, 14, 8, 7, 10, 10, 10],
                    "u": [2 * i, 0, 0, 0, 0, 0, 0],
                },
                "predicted": {"x": [10] * 7 if floor else [10, 0, 0, 0, 0, 0, 0]},
            }
        )
    notes = nominate_equations(graph, events, tolerances={"x": 0.5})
    return (
        candidate,
        metadata,
        notes,
        ValidationContext(
            targets=("x",), external_inputs=("u",), fitted_initialization=True
        ),
    )


def _runtime(row, context):
    m = CandidateModel.model_validate(row["candidate"])
    assert m.parent_candidate_id == "example"
    model = compile_candidate(m, context)
    forcing = PiecewiseLinearForcing(
        [0, 1], {"u": [2, 2]}, allowed_channels=context.forcing_channels
    )
    return m, model, forcing


def test_fixed_and_pulse_are_executable_and_preserve_previous_model():
    c, meta, notes, ctx = case()
    # Force the deterministic fresh-name generator to skip an unavailable channel.
    ctx = ctx.model_copy(
        update={"unavailable_observed_channels": ("equilibrium_pulse",)}
    )
    original = deepcopy(c)
    rows = materialize_nominated(c, meta, notes, ctx)
    assert original == c and all(r["status"] == "compiled" for r in rows)
    assert len({r["candidate"]["candidate_id"] for r in rows}) == len(rows) == 3
    assert rows == materialize_nominated(c, meta, notes, ctx)
    fixed = next(r for r in rows if r["revision"]["kind"] == "fixed")
    model, runtime, forcing = _runtime(fixed, ctx)
    assert runtime.rhs(0, [7], {"tau": 2}, forcing).tolist() == [1.5]
    assert (
        model.initial_conditions == CandidateModel.model_validate(c).initial_conditions
    )
    pulse = next(r for r in rows if r["revision"]["direction"] == 1)
    model, runtime, forcing = _runtime(pulse, ctx)
    q = runtime.state_names[-1]
    assert q == "equilibrium_pulse_1"
    gain, tau = "pulse_gain", "pulse_time_constant"
    params = {"tau": 2, gain: 0.0, tau: 5.0}
    assert runtime.initial_condition_value(q, {"u": 2, **params}) == 0
    assert runtime.rhs(0, [7, 0], params, forcing) == pytest.approx([-2.5, 0])
    params[gain] = 0.5
    q0 = runtime.initial_condition_value(q, {"u": 2, **params})
    cal = notes["x"]["calibration"]
    assert q0 == pytest.approx(
        0.5
        * cal["target_scale"]
        * (2 - cal["references"]["u"])
        / cal["source_scales"]["u"]
    )
    assert runtime.rhs(0, [7, q0], params, forcing) == pytest.approx(
        [(2 + q0 - 7) / 2, -q0 / 5]
    )


def test_modulation_uses_original_absolute_floor_and_nests_at_gain_zero():
    c, meta, note, ctx = case(12.5)
    rows = materialize_nominated(c, meta, note, ctx)
    r = next(
        r
        for r in rows
        if r["revision"] == {"kind": "modulated", "source": "u", "direction": 1}
    )
    _, model, forcing = _runtime(r, ctx)
    assert note["x"]["calibration"]["level"] == 10
    assert model.rhs(
        0, [7], {"tau": 2, "equilibrium_gain": 0}, forcing
    ) == pytest.approx([(12.5 - 7) / 2])
    value = 12.5 * np.exp(-0.1 * 2 / note["x"]["calibration"]["source_scales"]["u"])
    assert model.rhs(
        0, [7], {"tau": 2, "equilibrium_gain": 0.1}, forcing
    ) == pytest.approx([(max(value, 2) - 7) / 2])


def test_permissions_and_invalid_parent_fail_closed():
    c, m, notes, ctx = case()
    rows = materialize_nominated(
        c, m, notes, ctx.model_copy(update={"forbid_latent_states": True})
    )
    assert all(
        r["status"] == "inadmissible" and r["candidate"] is None
        for r in rows
        if r["revision"]["kind"] == "pulse"
    )
    result = materialize_nominated(
        c, m, notes, ctx.model_copy(update={"fitted_initialization": False})
    )
    assert all(
        "INVALID_INITIALIZATION_SYMBOL" in r["reason"]
        for r in result
        if r["revision"]["kind"] == "pulse"
    )
    for meta in (m | {"protected_states": ["x"]}, m | {"nonnegative_channels": ["u"]}):
        assert all(
            r["status"] == "inadmissible"
            for r in materialize_nominated(c, meta, notes, ctx)
        )
    c["initial_conditions"] = []
    assert all(
        "Parent failed" in r["reason"] for r in materialize_nominated(c, m, notes, ctx)
    )
