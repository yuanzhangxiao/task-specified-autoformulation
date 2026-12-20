"""Independent oscillatory traces for nested routing, replay and failure tests."""

from __future__ import annotations

import json
from copy import deepcopy
from statistics import fmean

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.orion_feedback import model
from scripts.orion_selection import fit, panel, phase, predict, select

pytest.importorskip("casadi")


def waves(t_unit=1.0, drive=1.0, reading=1.0, u="tap", y="tone"):
    """Command modulates a chirp with a partial, distinct from each fitted model."""
    t = np.linspace(0.0, 8.0, 33)
    rows = []
    for i, a in enumerate([0.0, 0.25, 0.5, 0.75, 1.0, 1.25]):
        x = a * np.sin(0.8 * t)
        z = 1.9 * t + 0.30 * a * (1.0 - np.cos(0.8 * t))
        signal = np.sin(z) + 0.14 * np.cos(2 * z) + 0.26 * x + 0.03 * i
        rows.append(
            {
                "trajectory_id": f"train_{i:03d}",
                "time": (t * t_unit).tolist(),
                "inputs": {u: (drive * x).tolist()},
                "targets": {y: (reading * signal).tolist()},
                "covariates": {},
                "auxiliaries": {},
            }
        )
    return rows


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(model, "STARTS", ((4.0, 0.25),))
    monkeypatch.setattr(model, "SEARCH", 7)
    monkeypatch.setattr(model, "FINISH", 3)
    monkeypatch.setattr(phase, "STARTS", ((0.5, 1.0),))
    monkeypatch.setattr(phase, "CAP", 8)
    monkeypatch.setattr(phase, "FINAL", 4)


def test_two_decisions_and_incomplete_candidates():
    models = {
        a: {"complexity": {"estimated": n}}
        for a, n in zip(select.ALL, (14, 19, 16, 2), strict=True)
    }
    scores = {"additive": 0.4, "modulated": 0.4, "phase": 0.2, "linear": 0.3}
    assert select.decide(scores, models) == {
        "ode": "additive",
        "numerical": "linear",
        "expanded": "phase",
        "expanded_numerical": "phase",
    }
    scores.update(additive=None, modulated=0.3)
    assert select.decide(scores, models)["numerical"] == "modulated"
    models["modulated"] = {"failure": "failed refit"}
    assert select.decide(scores, models)["ode"] is None
    assert select.decide(scores, models)["numerical"] == "linear"
    scores["linear"] = None
    assert select.decide(scores, models)["numerical"] is None


def test_phase_sensitivities_and_inactive_path():
    data, _ = phase._oriented(model.prepare(waves())[3])
    sim = phase.Simulation(data, 1)
    p = np.array(
        [
            1.0,
            0.3,
            0.84,
            1.3,
            0.03,
            1.3,
            0.93,
            0.2,
            0.08,
            -0.15,
            0.5,
            -0.1,
            0.12,
            -0.1,
            0.08,
            0.4,
        ]
    )
    y, j = sim.eval_point(p)
    np.testing.assert_allclose(
        y, np.concatenate([phase._curve(e, p, 1)[1:] for e in data]), atol=1e-10
    )
    for i in range(len(p)):
        d = np.zeros_like(p)
        d[i] = 1e-6
        gradient = (sim.eval_point(p + d)[0] - sim.eval_point(p - d)[0]) / (2 * d[i])
        np.testing.assert_allclose(gradient, j[:, i], atol=1e-7, rtol=1e-5)
    p[10:12] = 0.0
    p[12:14] = p[14:16]
    with pytest.raises(ValueError, match="Inactive"):
        phase._check(data, sim, p)


def test_phase_role_and_unit_change_and_insufficient_cycles(quick, tmp_path):
    rows = waves()
    alt = waves(4.0, -2.0, -8.0, "knob", "reading")[::-1]
    for i, r in enumerate(alt):
        r["trajectory_id"] = f"renamed_{i}"
    p = phase.fit(rows, tmp_path / "one")
    q = phase.fit(alt, tmp_path / "two")
    assert "failure" not in p and "failure" not in q
    u = phase.predict(p, inputs(rows[-1]))["tone"]
    v = phase.predict(q, inputs(alt[0]))["reading"]
    np.testing.assert_allclose(-8 * np.array(u), v, atol=1e-6, rtol=1e-6)
    for row in rows:
        row["targets"]["tone"] = row["time"]
    assert "three alternating" in phase.fit(rows, tmp_path / "monotone")["failure"]


def test_nested_cache_and_request(quick, tmp_path):
    rows = waves()
    d = fit(rows, checkpoint=tmp_path)
    assert d == fit(rows, checkpoint=tmp_path)
    ev = d["evidence"]
    for arm in select.ALL:
        values = [z["nmse"] for part in ev["inner"].values() for z in part[arm]]
        assert len(values) == len(rows)
        assert ev["scores"][arm] == (None if None in values else fmean(sorted(values)))
    assert d["choices"]["expanded"]
    req = inputs(rows[-1])
    z = predict(d, req, product="expanded")
    assert z["tone"][0] == req["initial"]["tone"]
    with pytest.raises(ValueError, match="input-only"):
        predict(d, {**req, "targets": rows[0]["targets"]}, product="expanded")
    bad = deepcopy(d)
    bad["evidence"]["scores"]["linear"] = 1e6
    with pytest.raises(ValueError, match="receipt"):
        predict(bad, req)
    rows[0]["targets"]["tone"][-1] += 0.17
    with pytest.raises(ValueError):
        fit(rows, checkpoint=tmp_path)


def test_train_seal_then_score(quick, tmp_path):
    root = tmp_path / "out"
    p = tmp_path / "novel"
    p.mkdir()
    (p / "proposer_prompt.txt").write_text("A signed response with nonlinear feedback.")
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": waves()}))
    receipts = panel.train(root, [p], 1)
    assert len(receipts["records"][p.name]) == 5
    with pytest.raises(FileNotFoundError):
        panel.score(root, [p])
    sealed = panel.freeze(root, [p])
    assert sealed == panel.freeze(root, [p])
    scores = panel.score(root, [p])
    assert scores["cases"][p.name]["summary"]["linear"]["scored"] == 6
    start = next((root / "original").glob("*/*/inner-*/feedback/modulated-0.json"))
    withheld = start.with_suffix(".missing")
    start.rename(withheld)
    with pytest.raises(FileNotFoundError):
        panel.freeze(root, [p])
    withheld.rename(start)
    assert panel.freeze(root, [p]) == sealed
    slot = next((root / "phase").glob("*/*/inner-*/fit.json"))
    slot.write_text(slot.read_text().replace('"value"', '"damaged"'))
    with pytest.raises(ValueError):
        panel.score(root, [p])
