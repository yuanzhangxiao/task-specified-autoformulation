"""Independent controls for positive grouped-rate proposals."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import grouped_rate_revision as gr
from autoformalism.research import public_age_ode as ode
from autoformalism.research.grouped_incidence import Bands
from scripts import revise_grouped_rate as cli


def synthetic():
    return {
        "states": [
            {"name": "x", "initial": "0", "rhs": "1"},
            {"name": "y", "initial": "1", "rhs": "-y"},
        ],
        "output": "(1-y) * x",
    }


def test_general_factor_edits_and_rejections():
    original = ode.specification(synthetic())
    saved = deepcopy(original)
    assert gr.factors(original) == ["1 - y", "x"]
    edits = gr.shapes(original)
    labels = [z["edit"] for z in edits.values()]
    assert labels == ["unchanged", "rate = (1 - y) ** 2 * x", "rate = (1 - y) * x ** 2"]
    for row in edits.values():
        assert row["spec"]["graph"] == original["graph"]
    assert saved == original
    for expr in ["x+y", "x*y*y"]:
        with pytest.raises(ValueError):
            gr.factors(ode.specification(synthetic() | {"output": expr}))
    assert all({"A", "B"} <= set("".join(terms)) for terms in gr.menu())


def test_grouping_uses_instantaneous_products_and_filters():
    pytest.importorskip("casadi")
    s = ode.specification(synthetic())
    model = gr.Columns(s, ["x", "x*x"], 8)
    averages = model.run(np.array([]))
    expected = np.diff((np.arange(9) / 20) ** 3) * 20 / 3
    np.testing.assert_allclose(averages[:, 1], expected)
    assert np.all(averages[:, 1] > averages[:, 0] ** 2)
    delay = gr.with_delay(s, "x", 0.1)
    averaged = gr.Columns(delay, ["memory"], 8).run(np.array([]))
    t = np.arange(9) / 20
    np.testing.assert_allclose(
        averaged[:, 0],
        20 * np.diff(t * t / 2 - 0.1 * t - 0.01 * np.exp(-t / 0.1)),
        rtol=1e-6,
    )
    with pytest.raises(ValueError):
        gr.with_delay(s, "x", 0)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_convex_gains_recover_counts(n):
    design = np.vander(np.arange(1.0, 10.0), n, increasing=True)
    target = np.arange(1.0, n + 1)
    exposure = np.arange(2, 11) * 1e5
    data = Bands((design @ target) * np.arange(2, 11), exposure, 0)
    err, gains, gap = gr.profile(data, design)
    assert gap < gr.GAP
    assert err @ err < 1e-7
    np.testing.assert_allclose(gains, target, rtol=1e-4)
    with pytest.raises(ArithmeticError):
        gr.profile(data, -design)


def test_boundary_and_guards():
    design = np.column_stack([np.ones(7), np.arange(1.0, 8.0)])
    data = Bands(np.full(7, 50), np.full(7, 1e5), 0)
    _, gains, _ = gr.profile(data, design)
    np.testing.assert_allclose(gains, [50, 0], atol=1e-10)
    assert not gr._trigger(data, {"curve": np.full(7, 50)})
    assert gr._trigger(data, {"curve": np.full(7, 10)}) == list(range(6))

    def row(dev, pct, cost):
        return {
            "fit": {"deviance": 1},
            "selection": {"deviance": dev, "signed_pct": pct},
            "cost": cost,
        }

    parent = row(10, [4, -5], 0)
    assert gr.choose({"bad": row(3, [0, 6], 1)}, parent) == "parent"
    assert gr.choose({"a": row(4, [2, 4], 2), "b": row(4.1, [1, 3], 1)}, parent) == "b"
    assert gr.choose({"a": row(4, [2, 4], 2), "b": row(4.3, [1, 3], 1)}, parent) == "a"


def test_no_trigger_lock_and_older_counts_do_not_leak(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    reply = synthetic()
    spec = ode.specification(reply)
    rates = ode.forecast(spec, {"params": {}, "scale": 1e6}, 17)["curve"][5:]
    data = Bands(np.round(rates), np.full(12, 1e5))
    with pytest.raises(ValueError, match="through 74"):
        cli.develop(spec, data, tmp_path, "unused")
    cli.experiment(data, reply, tmp_path)
    assert not (tmp_path / "evaluation.json").exists()
    lock = tmp_path / "final/locked.json"
    snapshot = lock.read_bytes()
    assert not (tmp_path / "development/screen.json").exists()
    data.cases[-2:] += 5000
    monkeypatch.setattr(gr, "joint", None)
    assert cli.experiment(data, reply, tmp_path, evaluate=True)["overall"] == "parent"
    assert snapshot == lock.read_bytes()
    assert (
        json.loads((tmp_path / "evaluation.json").read_text())["scores"]["parent"][
            "mape"
        ]
        > 0
    )
    data.cases[0] += 1
    with pytest.raises(ValueError, match="Changed"):
        cli.experiment(data, reply, tmp_path)


def test_fixed_lag_and_joint_fit_preserve_positive_branches():
    pytest.importorskip("casadi")
    spec = ode.specification(synthetic())
    pair = gr.factors(spec)
    product = gr.Columns(spec, ["x*(1-y)"], 13).run(np.array([])).ravel()
    data = Bands(np.round(1e6 * product[5:] + 1000), np.full(8, 1e5))
    screen = gr.fixed_slice(spec, {}, pair, data, None, None, gr.menu())
    chosen = gr.nominate(screen)
    assert chosen["status"] == "eligible"
    assert gr.fixed_forecast(spec, pair, chosen, data, 15)["fit"]["mape"] < 0.01
    fit = gr.joint(spec, pair, "1", data, cli.study.PLAN)
    assert fit["gains"]["1"] == pytest.approx(1000, abs=1)
    fit = gr.score(spec, pair, fit, data, 15)
    assert fit["fit"]["mape"] < 0.01


def test_triggered_search_recovers_a_known_missing_term(tmp_path):
    pytest.importorskip("casadi")
    # x=t, y=exp(-t). Integrate x(1-y) + 0.2x exactly across all age bands.
    t = np.arange(5, 18) / 20
    target = 20 * np.diff(0.6 * t**2 + (1 + t) * np.exp(-t))
    data = Bands(np.round(1e6 * target), np.full(12, 1e5))
    choice = cli.experiment(data, synthetic(), tmp_path, evaluate=True)
    decision = json.loads((tmp_path / "development/decision.json").read_text())
    summary = json.loads((tmp_path / "evaluation.json").read_text())["scores"]
    assert decision["trigger"]
    assert choice["joint"] == "original_B"
    assert summary["original_B"]["mape"] < 0.001
    assert summary["parent"]["mape"] > 1
    assert "evaluation" not in (tmp_path / "final/locked.json").read_text()
