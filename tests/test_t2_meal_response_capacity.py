"""Check the fixed response bases, strict training interface and selection rule."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_meal_response_capacity as trial
from scripts import t2_meal_local_response as local


def small_events():
    n = 181
    t = np.arange(n, dtype=float)
    z = np.zeros(n)
    row = {
        "trajectory_id": "train_a",
        "time": t,
        "inputs": {
            trial.prior.base.MEAL: z.copy(),
            trial.prior.base.INFUSION: z.copy(),
        },
        "targets": {"Gp": 100 + z, "I": 20 + z, "U": 3 + z},
        "auxiliaries": {"Gt": 115 + z, "EGP": 1.2 + z, "Uii": 1 + z},
    }
    food = deepcopy(row)
    food["trajectory_id"] = "train_b"
    food["inputs"][trial.prior.base.MEAL][12:23] = 0.4
    food["targets"]["I"] += 12 * np.exp(-(((t - 50.0) / 20) ** 2))
    parent = trial.prior.base.fit([row, food], "glucose_suppression", 0, 1)
    return [row, food], {"parent": parent, "calibration": None, "choice": None}


def test_local_law_is_causal_nonnegative_and_exact_on_rest():
    rows, ref = small_events()
    ep = local.fit(ref, rows, 12)
    before = trial.prior.seq.predict(ref, rows[0])
    for n, p in local.predict(ep, rows[0]).items():
        np.testing.assert_allclose(before[n], p, atol=1e-10)
    normal = local.predict(ep, rows[1])
    future = deepcopy(rows[1])
    for x in future["targets"].values():
        x[1:] = np.nan
    future["auxiliaries"]["EGP"][130:] = 0
    for n, p in local.predict(ep, future).items():
        assert p.min() >= 0
        np.testing.assert_allclose(p[:130], normal[n][:130], atol=1e-10)
    with pytest.raises(ValueError, match="parameters"):
        local.predict(ep | {"beta": []}, rows[1])
    with pytest.raises(ValueError, match="cohort"):
        local.fit(ref, rows[:1], 12)
    with pytest.raises(ValueError, match="positive training"):
        rows[0]["targets"]["I"][20] = 0
        local.fit(ref, rows, 12)


def test_mixture_commutes_with_causal_lag():
    basis = np.random.default_rng(124).normal(size=(2, 123, 4))
    a = np.array([1, 2, 3, 4])
    np.testing.assert_allclose(
        local._lag_basis(basis, 0.5) @ a,
        local.hist.sequence.base.ode._lag(basis @ a, np.zeros(2), local.TAU, 0.5),
        atol=1e-12,
    )


def test_guard_precedes_completeness_and_ties_prefer_fewer_centers():
    base = {
        "meal_events": 2,
        "late_events": 2,
        "peak_time_mae_min": 2,
        "rise_mae": 1,
        "late_change_mae": 0,
        "nmse": 0.3,
        "target_nmse": {"Gp": 0.2, "I": 0.4, "U": 0.3},
        "all_meal_checks_matched": [],
        "checks": {"timing": {"matched": 1}},
    }
    fit = {k: deepcopy(base) for k in trial.OPTIONS}
    select = deepcopy(fit)
    for k in ("12", "24", "96"):
        select[k]["all_meal_checks_matched"] = ["train_a"]
    select["96"]["all_meal_checks_matched"].append("train_b")
    fit["96"]["target_nmse"]["U"] = 0.31
    assert trial.select({"fit": fit, "selection": select}, 20) == "12"
