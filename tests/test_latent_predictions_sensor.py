"""Positive controls for the same search on a small, unrelated sensor model."""

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.coupled_revision.numeric import Engine
from scripts.latent_hybrid import explain
from scripts.latent_predictions import (
    challenge_score,
    composition,
    dynamics,
    fit,
    measurement,
    signatures,
)
from scripts.shape_screen.flow import Law, Schedule


def _instrument(inputs):
    """Supply only the incumbent graph and a triangular power schedule."""
    t = np.linspace(0, 12, 121)
    x = ca.SX.sym("state", 2)
    u = ca.SX.sym("power")
    p, e = ca.SX.sym("coeff", 0), ca.SX.sym("extra", 0)
    volts = 9 - 2 * x[1]
    core = ca.Function(
        "instrument",
        [x, u, p, e],
        [ca.vertcat(u, x[0] - x[1]), ca.vertcat(x[0], volts), ca.vertcat(x, volts)],
    )
    schedules, events = [], []
    for area, half_width in inputs:
        power = (area / half_width) * np.maximum(1 - abs(t / half_width - 1), 0)
        schedules.append(Schedule(np.zeros(2), power[:, None], np.diff(t)))
        events.append({"time": t, "inputs": {"power": power}, "initial": {"dose": 0}})
    law = Law(
        core,
        ["dose", "lag", "volts"],
        ["dose", "volts"],
        [],
        np.empty(0),
        [],
        schedules,
    )
    item = explain.transfer(law, events, "dose", "lag", "volts")
    return law, item, events


def _reference(inputs, serial, limited, split):
    """Generate observations separately, using the exact integrated triangular pulse."""
    rows = []
    for i, (area, half_width) in enumerate(inputs):

        def dose(t, a=area, w=half_width):
            p = np.clip(t / w, 0.0, 2.0)
            return a * np.where(p < 1, p * p / 2, 1 - (2 - p) ** 2 / 2)

        def rhs(t, state, source=dose):
            d = source(t)
            forcing = 1.45 * d / (1 + d / 2 if limited else 1)
            if serial:
                return [(forcing - state[0]) / 0.625, (state[0] - state[1]) / 0.625]
            return [(forcing - state[0]) / 1.25]

        ts = np.linspace(0, 12, 121)
        out = solve_ivp(
            rhs,
            [0, 12],
            np.zeros(2 if serial else 1),
            t_eval=ts,
            rtol=1e-11,
            atol=1e-12,
            method="DOP853",
        )
        assert out.success
        rows.append(
            {
                "trajectory_id": f"{split}_{i}",
                "split": split,
                "time": ts,
                "targets": {"dose": dose(ts), "volts": 9 - 2 * out.y[-1]},
            }
        )
    return rows


def _candidates(inputs, cal, params, sd, train=None):
    """Calibrate on training only and issue forecasts from public schedules."""
    law, item, events = _instrument(inputs)
    menu = measurement.Menu(events, item["time_constant"], ["power"])
    models = {}
    for family in signatures.OPERATORS:
        if family == composition.FAMILY:
            eq = composition.compose(law, item, events, cal)
        else:
            eq = dynamics.compile_law(law, item, events, cal, family)
        if train is not None:
            trial = fit.optimize(eq, 4, train, sd)
            assert 0 < trial["calls"] <= fit.BUDGET and trial["status"] > 0
            params[family] = trial
        fixed = dynamics.point(eq, params[family]["params"])
        y = Engine(fixed, 8)().y[:, 1].reshape(len(events), -1)
        coarse = Engine(fixed, 4)().y[:, 1].reshape(len(events), -1)
        gap = np.max(abs(coarse - y)) / sd["volts"]
        models[family] = {
            "fitted": {"curves": [{"volts": v} for v in y], "gap": gap, "warnings": []}
        }
    return (menu, "volts", sd["volts"]), models


@pytest.mark.parametrize(
    ("true_model", "serial", "limited"),
    [
        ("single", False, False),
        ("serial", True, False),
        ("saturating", False, True),
        ("serial_saturating", True, True),
    ],
)
def test_can_select_every_response_on_a_distinct_instrument(
    true_model, serial, limited
):
    train_inputs = [(0.5, 0.5), (2, 1), (0.95, 1.5)]
    train = _reference(train_inputs, serial, limited, "train")
    sd = {
        k: np.std(np.concatenate([r["targets"][k] for r in train]))
        for k in ("dose", "volts")
    }
    law, item, _ = _instrument(train_inputs)
    cal = dynamics.scale(law, item, train)
    fits = {}
    context, models = _candidates(train_inputs, cal, fits, sd, train)
    features = signatures.candidates(context, models)
    chosen = {
        tag: signatures.select(context[0], features, sd["volts"], tag)
        for tag in signatures.all_pairs()
    }
    best = min(fits, key=lambda k: fits[k]["fit_nmse"])
    assert best == true_model
    assert np.exp(fits[best]["params"]) == pytest.approx([1.45, 1.25], abs=2e-6)
    # The held-out pulse has a different area and duration. No refitting.
    unseen = [(1.3, 0.8)]
    test_context, forecasts = _candidates(unseen, cal, fits, sd)
    obs = _reference(unseen, serial, limited, "val")
    resolved = {"train": 0, "val": 0}
    for tag, choice in chosen.items():
        assert choice["issue"] is None
        for ctx, curves, truth in [
            (context, models, train),
            (test_context, forecasts, obs),
        ]:
            result = challenge_score.scores(ctx, tag, choice, curves, truth, "volts")
            assert not result["issue"]
            if best in tag.split("|"):
                side = "left" if tag.split("|")[0] == best else "right"
                assert result["match"] in {side, "both"}
                if result["match"] == side:
                    resolved[truth[0]["split"]] += 1
                assert result["observed"] == pytest.approx(
                    result["values"][best], abs=2e-6
                )
    assert resolved["train"] == 3
    assert resolved["val"] >= 2  # The narrower pulse can leave two forecasts close.
