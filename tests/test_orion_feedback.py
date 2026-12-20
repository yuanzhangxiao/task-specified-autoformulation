"""Controls using independent synthetic dynamics, with arbitrary channel labels."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research.integrated_forecast import inputs
from scripts.orion_feedback import fit, model, predict
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_feedback.dynamics import NAMES, STEP, replay
from scripts.orion_feedback.optimize import Rollout, seed

pytest.importorskip("casadi")


def sample(source="gust", target="yaw"):
    # Damped nonlinear pendulum driven by a filtered external signal.
    def row(i, gain, y0):
        t = np.linspace(0.0, 5.0, 31)
        u = gain * np.sin(1.3 * t)

        def f(ti, x):
            m, a, b, y = x
            return [
                3 * (gain * np.sin(1.3 * ti) - m),
                b,
                m - 0.45 * b - 2 * np.sin(a),
                1.3 * a - 0.7 * y,
            ]

        y = solve_ivp(
            f,
            (0.0, 5.0),
            [0.0, 0.25, 0.4, y0],
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
            t_eval=t,
        ).y[-1]
        return {
            "trajectory_id": f"train_{i:03d}",
            "time": t.tolist(),
            "inputs": {source: u.tolist()},
            "targets": {target: y.tolist()},
            "covariates": {},
            "auxiliaries": {},
        }

    return [
        row(i, a, b)
        for i, (a, b) in enumerate([(-1, 0.5), (0.25, 0.2), (0.25, -0.7), (1.0, 0.0)])
    ]


def test_shared_start_evidence():
    rows = sample()
    _, _, s, events = prepare(rows)
    assert start_evidence(events)["decay"] == pytest.approx(0.7 * s["time"])
    rows[2]["targets"]["yaw"][-1] += 0.05
    assert start_evidence(prepare(rows)[3])["decay"] is None
    assert start_evidence(prepare(rows[:2])[3])["pairs"] == 0


def test_closed_loop_sensitivities_and_ragged_mesh():
    rows = sample()
    rows[0]["time"].pop(4)
    rows[0]["inputs"]["gust"].pop(4)
    rows[0]["targets"]["yaw"].pop(4)
    events = prepare(rows)[3]
    simulator = Rollout(events)
    p = seed(events, 0.5, 0.25)
    p[14:] = [0.2, -0.14, 0.31, -0.03, 0.26]
    y, j = simulator.evaluate(p)
    expected = np.concatenate([replay(e, p.tolist(), step=STEP)[1:] for e in events])
    np.testing.assert_allclose(y, expected, atol=1e-11)
    for k in range(len(NAMES)):
        dp = np.zeros_like(p)
        dp[k] = 1e-6
        slope = (simulator.evaluate(p + dp)[0] - simulator.evaluate(p - dp)[0]) / (
            2 * dp[k]
        )
        np.testing.assert_allclose(slope, j[:, k], rtol=5e-5, atol=1e-7)


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(model, "STARTS", ((4.0, 0.25),))
    monkeypatch.setattr(model, "SEARCH", 12)
    monkeypatch.setattr(model, "FINISH", 4)


def test_renamed_reordered_and_resumed(tmp_path, short):
    rows = sample()
    fitted = fit(rows, checkpoint=tmp_path)
    assert fit(rows, checkpoint=tmp_path) == fitted
    renamed = sample("left", "right")[::-1]
    for i, r in enumerate(renamed):
        r["trajectory_id"] = f"alternative_{i}"
    other = fit(renamed)
    assert other["parameters"] == fitted["parameters"]
    assert other["training_nmse"] == fitted["training_nmse"]
    assert fitted["training_nmse"] < 1.0
    assert fitted["audit"]["training_grid_max_gap"] <= 1e-3
    assert min(fitted["audit"]["probe_rms_output_sd"].values()) > 0
    forecast = predict(json.loads(json.dumps(fitted, allow_nan=False)), inputs(rows[0]))
    assert forecast["yaw"] == predict(other, inputs(renamed[-1]))["right"]
    assert forecast["yaw"][0] == rows[0]["targets"]["yaw"][0]
    with pytest.raises(ValueError):
        fit(renamed, checkpoint=tmp_path)


def test_fail_closed_and_no_future_observation(short):
    rows = sample()
    fitted = fit(rows)
    e = deepcopy(inputs(rows[0]))
    curve = predict(fitted, e)["yaw"]
    e["inputs"]["gust"][-1] += 2
    assert np.allclose(predict(fitted, e)["yaw"][:-1], curve[:-1], atol=1e-9)
    with pytest.raises(ValueError, match="input-only"):
        predict(fitted, {**e, "targets": rows[0]["targets"]})
    with pytest.raises(ValueError, match="seal"):
        predict({**fitted, "converged": None}, e)
    e["time"][1] = e["time"][0]
    with pytest.raises(ValueError, match="increasing"):
        predict(fitted, e)
    malformed = deepcopy(rows)
    malformed[0]["inputs"]["extra"] = [0.0] * 31
    with pytest.raises(ValueError, match="one inputs"):
        fit(malformed)
    rows[0]["inputs"]["gust"][4] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        fit(rows)
    for r in rows:
        r["inputs"]["gust"] = [0.0] * 31
    with pytest.raises(ValueError, match="Unexcited"):
        fit(rows)


def test_reject_bypass_and_reject_cancelling_transfer():
    data = prepare(sample())[3]
    sim = Rollout(data)
    p = seed(data, 0.5, 1.0)
    p[8] = p[11] = 0.0
    p[18] = 1.0
    with pytest.raises(ValueError, match="required pathway"):
        model._audit(p, sim, data)
    # Even nonzero explicit drive can cancel the memory contribution exactly.
    p[8] = p[16] = 1.0
    with pytest.raises(ValueError, match="required pathway"):
        model._audit(p, sim, data)


def test_cli_split_resume_and_missing_seal(tmp_path, short):
    from scripts.orion_feedback import panel as driver

    root = tmp_path / "out"
    packet = tmp_path / "test_public"
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(
        "A signed response with nonlinear feedback."
    )
    (packet / "train.json").write_text(json.dumps({"name": "train", "rows": sample()}))
    result = driver.train(root, [packet])
    assert len(result["records"][packet.name]) == 5
    assert driver.train(root, [packet]) == result
    with pytest.raises(FileNotFoundError):
        driver.score(root, [packet])
    forecasts = driver.freeze(root, [packet])
    assert driver.freeze(root, [packet]) == forecasts
    summary = driver.score(root, [packet])["cases"][packet.name]["summary"]
    assert summary["selected"]["scored"] == 4
    stored = root / "predictions.json"
    stored.write_text(stored.read_text().replace("predicted", "tampered"))
    with pytest.raises(ValueError):
        driver.score(root, [packet])
