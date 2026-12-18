"""Check localized optimization and independent guards using two forced integrators."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import (
    discovery_checks,
    feedback_windows,
    fit_contrasts,
    response_shape,
)
from autoformalism.research.feature_refit import _square
from autoformalism.research.feedback_limits import Limits
from autoformalism.research.fit_protection import ROUND_OFF
from autoformalism.research.staged_fit_search import Search

PREFIX = "d/train_2/train_0/x/z/"
RMSE = np.sqrt((36 + 49) / 2)


@pytest.fixture(scope="module")
def example():
    """Two matching controls and one signed pulse, with a delayed second output."""
    train = []
    for i in range(3):
        on = int(i == 2)
        x = 10 + on * np.array([0, 0, 2, 3, 2, 1, 0, 0, 0])
        z = 100 + np.arange(9) - on * np.array([0, 0, 0, 0, 1, 2, 1, 0, 0])
        d = on * np.array([0, 2, 2, -1, -2, -1, 0, 0, 0])
        train.append(
            {
                "trajectory_id": f"train_{i}",
                "time": list(range(9)),
                "inputs": {"d": d.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {"x": x.tolist(), "z": z.tolist()},
            }
        )
    names = ["x", "z"]
    spec = {
        "graph": {
            "variable_types": dict.fromkeys(names, "differential"),
            "initializers": {
                n: {"mode": "observed_initial", "channel": n} for n in names
            },
            "sources": {n: ["d"] for n in names},
        },
        "formula": {
            "equations": {n: f"k_{n} * d" for n in names},
            "parameters": {"k_x": 1.0, "k_z": -2.0},
            "initializers": {},
        },
    }
    contract = {"targets": names, "required_inputs": ["d"], "external_inputs": ["d"]}
    engine = Search(contract, spec, train, {"unused_inputs": [], "fixed": {}}, 100)
    values = engine.model.run(engine.records, engine.start)
    curves = [
        {
            "trajectory_id": row["trajectory_id"],
            "time": row["time"],
            "observed": row["targets"],
            "predicted": dict(zip(names, out.tolist(), strict=True)),
        }
        for row, (out, _) in zip(train, values, strict=True)
    ]
    scales = engine.scales
    report = {
        "contrasts": fit_contrasts.assess(contract, train, curves, scales),
        "events": {
            r["trajectory_id"]: discovery_checks.error([r], scales)[1] for r in curves
        },
    }
    report["response_shape"] = response_shape.assess(report, curves)
    evidence = feedback_windows.assess(report, curves, scales, train=train)
    return engine, evidence, curves


def test_physical_value_and_scales(example):
    engine, _, curves = example
    limits = Limits(*example)
    errors = limits.errors(curves[::-1])
    # z changes by -6 and -7 at t=2,3. Observed z has not yet responded.
    np.testing.assert_allclose(
        limits.objective(errors)[:, 0], np.array([-6, -7]) / RMSE
    )
    result = limits.compare(curves[::-1])
    assert result["fraction"] == pytest.approx(1)
    assert result["window_rmse"] == pytest.approx(RMSE)
    assert not result["violations"] and set(result["near_limit"]) == limits.base.keys()
    sd = engine.scales["z"]
    expected = {
        "level/train_0/z": np.mean(np.arange(1, 9) ** 2),
        PREFIX + "primary_peak": 49,
        PREFIX + "peak": 1,
        PREFIX + "amplitude": 25,
        PREFIX + "waveform": np.mean(np.square([-2, -6, -7, -3, 1, 1, 0, 0])),
    }
    for key, value in expected.items():
        assert limits.base[key] == pytest.approx(value / sd**2)


def test_residual_loss_and_all_guard_jacobians(example):
    """Include negative fitted extrema and tangent components on both sides."""
    limits = Limits(*example)
    errors = limits.errors(example[2])
    tangent = np.random.default_rng(517).normal(size=(*errors.shape[:2], 3))

    def values(v):
        residual = limits.objective(v)
        return np.vstack((residual, _square(residual), *limits.guards(v)))

    analytic = values(np.concatenate((errors, tangent), axis=-1))
    np.testing.assert_allclose(analytic[:, 0], values(errors)[:, 0])
    step = 1e-5
    for j in range(3):
        change = step * tangent[:, :, j : j + 1]
        finite = (values(errors + change) - values(errors - change))[:, 0] / (2 * step)
        np.testing.assert_allclose(analytic[:, j + 1], finite, rtol=1e-6, atol=1e-7)


def test_moving_fitted_peak_does_not_move_observed_landmarks_or_window(example):
    limits = Limits(*example)
    trial = deepcopy(example[2])
    z = trial[-1]["predicted"]["z"]
    z[2:4] = [97, 96.5]
    z[7] = 109  # New fitted extremum after the original response window.
    moved = limits.compare(trial)
    assert moved["fraction"] == pytest.approx(0.5)
    assert PREFIX + "amplitude" in moved["violations"]
    assert PREFIX + "primary_peak" not in moved["violations"]
    assert PREFIX + "peak" in moved["near_limit"]
    z[7], z[5] = 100, 100  # Loss at the measured extremum alone worsens.
    late = limits.compare(trial)
    assert PREFIX + "peak" in late["violations"]
    assert PREFIX + "amplitude" not in late["violations"]


def test_matching_level_drift_has_separate_limits(example):
    limits = Limits(*example)
    trial = deepcopy(example[2])
    for c in trial:
        c["predicted"]["z"][4] -= 1
    result = limits.compare(trial)
    assert result["fraction"] == pytest.approx(1)
    assert result["violations"] == [f"level/train_{i}/z" for i in range(3)]


def test_half_roundoff_reserve_in_optimization_only(example):
    limits = Limits(*example)
    trial = deepcopy(example[2])
    trial[1]["predicted"]["x"][7] += (
        np.sqrt(8 * 0.75 * ROUND_OFF) * example[0].scales["x"]
    )
    key = "level/train_1/x"
    guards = dict(zip(limits.base, limits.guards(limits.errors(trial)), strict=True))
    assert guards[key][0] < 0
    assert key in limits.compare(trial)["near_limit"]


@pytest.mark.parametrize(
    "fault", ["split", "observation", "duplicate", "time", "nonfinite"]
)
def test_wrong_replay_rejected(example, fault):
    limits = Limits(*example)
    trial = deepcopy(example[2])
    if fault == "split":
        trial[1]["trajectory_id"] = "test_1"
    elif fault == "observation":
        trial[1]["observed"]["z"][2] += 1
    elif fault == "duplicate":
        trial.append(trial[1])
    elif fault == "time":
        trial[1]["time"][2] += 0.1
    else:
        trial[1]["predicted"]["x"][2] = np.nan
    with pytest.raises(ValueError):
        limits.compare(trial)


@pytest.mark.parametrize(
    "change", [None, {"rmse": 0}, {"rmse": 1}, {"hi": 10}, {"off": "train_2"}]
)
def test_invalid_or_stale_objective_rejected(example, change):
    engine, evidence, curves = example
    select = evidence["selection"] | change if change else None
    with pytest.raises(ValueError):
        Limits(engine, evidence | {"selection": select}, curves)
