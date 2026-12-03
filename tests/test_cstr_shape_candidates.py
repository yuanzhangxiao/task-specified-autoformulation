"""Whole-event fitting and analytic supplied-stock balance controls."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.search.topology_compatibility import CompleteTrajectory
from scripts import cstr_shape_candidates as cstr


def model():
    return {
        "law": cstr.STOCK,
        "stock": "C",
        "feed": "Cf",
        "unit": "relative concentration",
        "supplied_channels": ["Tj", "Tf", "C", "Cf"],
        "best": {"a": 0.6, "b": 0.25, "c": 6, "k": 2},
    }


def example(n, irregular=True):
    t = np.linspace(0, 4, 31)
    if irregular:
        t = t**1.2
    return {
        "time": t.tolist(),
        "T0": 320.0 + n,
        "Tj": (309 + 5 * np.exp(-t)).tolist(),
        "Tf": (327 + n + t / 3).tolist(),
        "Cf": (2 + 0.2 * np.sin(t)).tolist(),
        "C": (0.8 + (n + 1) * 0.07 * np.sin(t)).tolist(),
    }


def training_rows():
    rows = []
    for n in range(4):
        x = example(n)
        rows.append(
            CompleteTrajectory(
                trajectory_id=f"train_{n:03d}",
                time=x["time"],
                inputs={k: x[k] for k in ("Cf", "Tf")},
                auxiliaries={k: x[k] for k in ("C", "Tj")},
                targets=cstr.forecast(model(), x),
                covariates={},
            )
        )
    return rows


@pytest.mark.parametrize("irregular", [False, True])
def test_exact_forecast_and_causality(irregular):
    x = example(1, irregular)
    t = x["time"]
    z = x["T0"] + 2 * x["C"][0]
    expected = [x["T0"]]
    for i, (left, right) in enumerate(pairwise(t)):

        def rate(time, state):
            c, cf, tj, tf = [np.interp(time, t, x[k]) for k in ("C", "Cf", "Tj", "Tf")]
            temp = state - 2 * c
            return 0.6 * (tf - temp) + 0.25 * (tj - temp) + 6 * (cf - c)

        z = solve_ivp(rate, (left, right), [z], rtol=1e-12, atol=1e-13).y[0, -1]
        expected.append(z - 2 * x["C"][i + 1])
    result = cstr.forecast(model(), x)["T"]
    np.testing.assert_allclose(result, expected, atol=1e-8, rtol=0)
    cut = 11
    short = {k: v if k == "T0" else v[:cut] for k, v in x.items()}
    np.testing.assert_allclose(cstr.forecast(model(), short)["T"], result[:cut])


def test_channel_contract_and_heat_sign():
    spec = {"targets": ["T"], "external_inputs": ["Tf"], "auxiliaries": ["C", "Tj"]}
    assert len(cstr.inventory(spec)) == 12
    public = cstr.inventory()
    assert {k for k, v in public.items() if v["law"] == cstr.STOCK} == {
        "stock_balance__C__Cf",
        "stock_balance__Tj__Tf",
        "stock_balance__Tj__Tjf",
    }
    x = example(0)
    with pytest.raises(ValueError, match="forcing"):
        cstr.forecast(model(), {**x, "future_T": [100]})
    with pytest.raises(ValueError, match="negative reaction heat"):
        cstr.forecast(model(), {**x, "Cf": [0.0] * len(x["time"])})


def test_stock_fit_recovers_shared_parameters_and_training_boundary():
    rows = training_rows()
    fitted = cstr.fit(rows, "stock_balance__C__Cf", "full")
    assert fitted["valid"] and max(fitted["events"].values()) < 1e-14
    assert fitted["model"]["best"] == pytest.approx(model()["best"], rel=1e-5)
    with pytest.raises(ValueError, match="training"):
        cstr.fit([rows[0].model_copy(update={"trajectory_id": "val_0"})], cstr.STOCK)
    with pytest.raises(ValueError, match="Repeated"):
        cstr.fit([rows[0], rows[0]], cstr.CONTROL)
    with pytest.raises(ValueError, match="Unregistered"):
        cstr.fit(rows, "handpicked")
    with pytest.raises(ValueError, match="full fit"):
        cstr.fit(rows, "stock_balance__C__Cf", "validation")


def test_unit_matching_and_fit_are_invariant_to_renaming_stock_and_feed():
    spec = {
        "targets": ["T"],
        "external_inputs": ["Tf", "source"],
        "auxiliaries": ["Tj", "inventory"],
        "public_prompt": (
            "- inventory(t): tracer inventory [unit: zUnit]\n"
            "- source(t): tracer supply [unit: zUnit]\n"
            "- C(t): unrelated observed source [unit: other]\n"
        ),
    }
    assert cstr.matched_stocks(spec) == [("inventory", "source", "zUnit")]
    rows = [
        r.model_copy(
            update={
                "inputs": {"Tf": r.inputs["Tf"], "source": r.inputs["Cf"]},
                "auxiliaries": {
                    "Tj": r.auxiliaries["Tj"],
                    "inventory": r.auxiliaries["C"],
                },
            }
        )
        for r in training_rows()
    ]
    family = "stock_balance__inventory__source"
    result = cstr.fit(rows, family, "screen", spec=spec)
    assert result["valid"] and max(result["events"].values()) < 1e-10
    assert result["model"]["stock"] == "inventory"
    assert result["model"]["feed"] == "source"
    contradictory = spec | {
        "public_prompt": spec["public_prompt"]
        + "- source(t): supply [unit: different]\n"
    }
    assert cstr.matched_stocks(contradictory) == []
