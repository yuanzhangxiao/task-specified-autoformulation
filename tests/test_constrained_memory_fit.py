"""Matched fixed-rate least squares and original-equation turn constraints."""

import json

import numpy as np
import pytest

from autoformalism.research import constrained_memory_fit as fit
from autoformalism.research import local_scalar_extension as family
from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.memory_turn_constraints import audit_turns, turn_constraints


def example(*, conflict=False, exact=False):
    t = np.linspace(0.0, 6.0, 49)
    model = {
        "kind": "lag",
        "names": ["u"],
        "target": "y",
        "drivers": ["u"],
        "input_centers": [0.0],
        "gain": 0.4,
        "decay": 1.5,
        "latent_initial": 4.0,
        "terms": [{"kind": "contrast", "channels": ["y", "u"], "coefficient": -0.5}],
    }
    if exact:
        signals = [np.zeros_like(t), np.sin(t), -np.sin(t)]
        model["input_centers"] = [float(np.mean(np.concatenate(signals)))]
    else:
        signals = [np.zeros_like(t)] * 5
    rows = []
    for i, u in enumerate(signals):
        curve = family.forecast(model, t, 0.0, {"u": u})
        if not exact and i:
            curve = -curve if conflict else np.zeros_like(t)
        rows.append(
            {
                "id": f"train_{i}",
                "time": t,
                "targets": {"y": curve},
                "supplied": {"u": u},
            }
        )
    trigger = constant_input_turns(
        rows,
        "y",
        supplied_names=["u"],
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=0.05,
    )
    return model, rows, turn_constraints(rows, "y", trigger)


def test_duplicate_controls_with_different_observations_require_an_active_constraint():
    model, rows, cs = example()
    result = fit.profile_memory(model, rows, cs, rate_points=2)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    plain, hard = (result["winners"][k] for k in ("unconstrained", "constrained"))
    assert not plain["audit"]["passed"]
    assert hard["audit"]["passed"] and hard["train_nmse"] > plain["train_nmse"]
    assert len(result["profiles"]) == result["rate_pairs"]
    assert sorted((r["feedback"], r["decay"]) for r in result["profiles"]) == [
        (a, d)
        for a in result["policy"]["feedback_grid"]
        for d in result["policy"]["decay_grid"]
    ]
    for w in (plain, hard):
        model = w["model"]
        curves = {
            r["id"]: family.forecast(model, r["time"], 0.0, r["supplied"]) for r in rows
        }
        assert audit_turns(cs, curves) == w["audit"]
        mse = np.mean(
            [np.mean((curves[r["id"]] - r["targets"]["y"]) ** 2) for r in rows]
        )
        scale = np.var(np.concatenate([r["targets"]["y"] for r in rows]))
        assert mse / scale == pytest.approx(w["train_nmse"])
        assert model["terms"][0]["coefficient"] == pytest.approx(w["feedback"])


def test_fixed_rates_with_contradictory_matched_events_return_no_constrained_model():
    model, rows, cs = example(conflict=True)
    result = fit.profile_memory(model, rows, cs, rate_points=2)
    assert result["winners"]["unconstrained"]
    assert result["winners"]["constrained"] is None
    assert result["status_counts"]["constrained"]["conditional_lp_infeasible"] > 0
    assert set(result["status_counts"]["constrained"]) <= {
        "conditional_lp_infeasible",
        "unresolved",
    }


def test_archive_rate_pair_keeps_a_perfect_fit():
    model, rows, cs = example(exact=True)
    result = fit.profile_memory(model, rows, cs, rate_points=2)
    for arm in ("constrained", "unconstrained"):
        assert result["winners"][arm]["train_nmse"] < 1e-18
        assert result["winners"][arm]["audit"]["passed"]
    assert result == fit.profile_memory(model, list(reversed(rows)), cs, rate_points=2)


@pytest.mark.parametrize("with_feedback", [True, False])
def test_affine_design_reproduces_tied_coefficients_and_input_increments(with_feedback):
    model, rows, cs = example(exact=True)
    model["terms"] = [
        {"kind": "level", "channels": ["u"], "coefficient": 1.2},
        {"kind": "increment", "channels": ["u"], "coefficient": -0.7},
        {"kind": "constant", "channels": [], "coefficient": 3.0},
    ]
    if with_feedback:
        model["terms"].extend(
            [
                {"kind": "level", "channels": ["y"], "coefficient": -2.0},
                {"kind": "contrast", "channels": ["u", "y"], "coefficient": 0.1},
            ]
        )
    mat, orig, events, idx, scale = fit._problem(model, rows, cs)
    # Equal poles are also a supported repeated-root case.
    a, decay = (-0.7 if with_feedback else 0.0), 0.7
    base, basis, design, offset, *_ = fit._design(
        model, events, idx, mat, orig, a, decay, cs, scale
    )
    values = np.linspace(-0.4, 0.9, basis.shape[1] + 2)
    beta = base + basis @ values[:-2]
    assert float(mat[1] @ beta) == pytest.approx(a)
    actual = model | {
        "decay": decay,
        "gain": values[-2],
        "latent_initial": values[-1],
        "terms": [
            v | {"coefficient": b} for v, b in zip(model["terms"], beta, strict=True)
        ],
    }
    for key, e in events.items():
        y = family.forecast(actual, e.time, e.target[0], {"u": e.signals[:, 0]})
        np.testing.assert_allclose(y, offset[key] + design[key] @ values, atol=1e-12)
    if not with_feedback:
        assert fit._rate_grid(model, events, mat, orig, 2)[0] == [0.0]


def test_profile_refuses_outside_certificate_domain():
    model, rows, cs = example()
    with pytest.raises(ValueError, match="grid points"):
        fit.profile_memory(model, rows, cs, rate_points=True)
    with pytest.raises(ValueError, match="turn witnesses"):
        fit.profile_memory(model, rows, [])
    with pytest.raises(ValueError, match="fitting-only centering"):
        fit.profile_memory(model | {"input_centers": [2.0]}, rows, cs)
    with pytest.raises(ValueError, match="train_"):
        fit.profile_memory(model, [rows[0] | {"id": "val_0"}], cs)
    with pytest.raises(ValueError, match="endpoints"):
        fit.profile_memory(model, rows, [cs[0] | {"observed_values": [-1.0, -2.0]}])
