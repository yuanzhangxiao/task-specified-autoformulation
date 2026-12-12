"""Check the equation-only controls on synthetic trajectories without archived fits."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.trajectory_function_fitting import _Rollout, _rows
from scripts import t2_insulin_undershoot_fits as legacy
from scripts import t2_meal_revision_fits as meal
from scripts.audit_public_latent_fit import independent_forecast
from scripts.reference_equations import build


def _forecast(spec, row, parameters):
    names = list(row["targets"])
    model = _Rollout(spec["graph"], spec["formula"], names, substeps=8)
    (trajectory,) = _rows([row], "val")
    assert set(parameters) == set(model.parameters)
    vector = [parameters[key] for key in model.parameters]
    return model.run([model.record(trajectory)], vector)[0][0]


def _event(index):
    t = np.arange(81.0)
    pulse = np.maximum(0, 1 - abs(t - 25) / 10)
    return {
        "trajectory_id": f"train_{index:03d}",
        "time": t,
        "targets": {"Gp": 155 + t / 2, "I": 25 + t / 4, "U": 2 + t / 40},
        "inputs": {
            meal.MEAL: index * pulse,
            meal.INFUSION: index * 0.4 * np.roll(pulse, 18),
        },
        "auxiliaries": {"Gt": 100 + t / 5, "EGP": 2 - t / 100, "Uii": 1 + t / 500},
        "covariates": {},
    }


def test_modulation_matches_causal_lag_solver_and_nests_fixed_floor():
    rows = [_event(0), _event(1)]
    spec = build("t2-modulated", rows)
    row = _event(1) | {"trajectory_id": "val_000"}
    row["targets"]["Gp"][0] = 135
    p = {
        "rm": 0.15,
        "rg": -0.1,
        "ri": 0.75,
        "ra": 0.35,
        "g0": -0.2,
        "gt": 0.18,
        "ge": 0.07,
        "gm": 0.72,
        "i0": -0.45,
        "ie": -0.3,
        "im": 0.35,
        "iv": 0.21,
        "ig": 0.65,
        "d0": 0.12,
        "dg": 0.19,
        "dt": -0.11,
        "da": 0.47,
        "k": 0.7,
    }
    scale = np.sqrt(80)
    old = {
        "log_tau_meal": np.log(scale) + 0.5 - p["rm"],
        "log_tau_glucose": np.log(scale) + 0.5 - p["rg"],
        "log_tau_insulin": np.log(scale) + 0.5 - p["ri"],
        "log_tau_action": np.log(scale) + 0.5 - p["ra"],
        "g_offset": p["g0"],
        "g_tissue": p["gt"],
        "g_egp": p["ge"],
        "g_meal": p["gm"] ** 2,
        "i_offset": p["i0"],
        "i_egp": p["ie"],
        "i_meal": p["im"] ** 2,
        "i_infusion": p["iv"] ** 2,
        "i_glucose": p["ig"] ** 2,
        "d_offset": p["d0"],
        "d_glucose": p["dg"],
        "d_tissue": p["dt"],
        "d_action": p["da"] ** 2,
        "suppression_gain": p["k"] ** 2,
    }
    stats = meal._normalizers(rows)
    forcing = meal._forcing([row], stats, 128)
    expected = legacy._curves(old, stats, forcing, 37.5, 180)[0]
    actual = _forecast(spec, row, p)
    np.testing.assert_allclose(actual, expected.T, rtol=0, atol=2e-4)
    fixed = _forecast(
        build("t2-fixed", rows), row, {k: v for k, v in p.items() if k != "k"}
    )
    np.testing.assert_allclose(
        _forecast(spec, row, p | {"k": 0}), fixed, rtol=0, atol=1e-10
    )
    assert (fixed[1] - actual[1]).max() > 1
    altered = deepcopy(row)
    for name, values in altered["targets"].items():
        values[0 if name == "U" else 1 :] = 9999
    np.testing.assert_array_equal(_forecast(spec, altered, p), actual)
    with pytest.raises(ValueError, match="train trajectory"):
        build("t2-fixed", [row])


def test_reactor_stock_shift_matches_direct_temperature_equation():
    t = np.arange(10.0)
    row = {
        "trajectory_id": "train_000",
        "time": t,
        "targets": {"T": 350 + 2 * t},
        "inputs": {"Tf": 353 + t, "Tjf": 329 + t, "Cf": 1.5 + 0.05 * t},
        "auxiliaries": {"C": 1 + t / 10, "Tj": 345 + t / 2},
        "covariates": {},
    }
    spec = build("cstr-easy", [row])
    pred = _forecast(
        spec,
        row | {"trajectory_id": "val_001"},
        {"a": 0.6, "b": 0.3, "c": 0.15, "k": 0.4},
    )[0]
    # The scale is 3 and sd(T)/sd(C) = 20. Substitute C'=0.1 directly.
    # For y = T-350, y' = -0.3*y + (0.6 - 0.5 + 0.5 - 0.8) + 0.2*t.
    decay = -np.expm1(-0.3 * t)
    expected = 350 + (-0.2 * decay + 0.2 * (t - decay / 0.3)) / 0.3
    np.testing.assert_allclose(pred, expected, atol=2e-7, rtol=0)


def test_reactor_memories_match_physical_rate_units_and_shared_initials():
    t = np.arange(10.0)
    u = {"Cf": 1 + t / 10, "Tf": 351 + np.sin(t), "Tjf": 330 - t**2 / 20}
    row = {
        "trajectory_id": "train_000",
        "time": t,
        "inputs": u,
        "auxiliaries": {},
        "covariates": {},
        "targets": {"T": 350 + t},
    }
    spec = build("cstr-memory", [row])
    p = {
        "b": 0.3,
        "a": 0.45,
        "f": 0.2,
        "j": -0.12,
        "gx": 0.15,
        "gw": -0.25,
        "r": 0.4,
        "rx": 0.8,
        "rw": 0.2,
        "x0": -1.2,
        "w0": 0.05,
    }
    # Each contribution z in physical units is the normalized memory times sd(T)/3.
    y = np.std(row["targets"]["T"]) / 3
    model = {
        "target": "T",
        "target_center": 350,
        "drivers": ["Cf", "Tjf"],
        "names": list(u),
        "input_centers": [1, 351, 330],
        "offset": 0.3 * y,
        "rates": np.exp([-0.1, 0.3, -0.3]) / 3,
        "direct_gains": y
        * np.array([0.45, 0.2, -0.12])
        / np.std(list(u.values()), axis=1),
        "latent_gains": y
        / 3
        * np.array([0.15 / np.std(u["Cf"]), -0.25 / np.std(u["Tjf"])]),
        "latent_initials": y * np.array([-1.2, 0.05]),
    }
    event = row | {"trajectory_id": "val_000", "targets": {"T": 355 + t}}
    expected = independent_forecast(model, t, 355, u)
    np.testing.assert_allclose(
        _forecast(spec, event, p)[0], expected, atol=4e-7, rtol=0
    )
