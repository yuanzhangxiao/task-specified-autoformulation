"""Synthetic signed systems. No dependence on a packet or a fitted endpoint."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.orion_cycles import oscillator as osc
from scripts.orion_feedback.data import Event, prepare

pytest.importorskip("casadi")


def point():
    return np.array(
        [
            1.8,
            0.51,
            1.1,
            0.96,
            0.7,
            0.3,
            -0.7,
            0.2,
            -0.8,
            0.6,
            0.12,
            -0.48,
            0.09,
            1.41,
            1.2,
            0.2,
            0.33,
            0.28,
            -0.22,
            0.08,
            0.25,
            -0.19,
        ]
    )


def waves():
    """Relaxation of a chirped periodic source under a signed command."""
    t = np.linspace(0, 11, 67)
    rows = []
    for i, a in enumerate([0.0, -0.45, 0.20, 0.65, 1.0, 0.0]):
        u = a * np.sin(1.7 * t)
        y = (
            np.sin(1.8 * t + 0.6 * u)
            + 0.3 * np.cos(3.6 * t)
            + 0.16 * a * np.sin(0.4 * t)
            + 0.07 * i * np.exp(-0.5 * t)
        )
        rows.append(
            {
                "trajectory_id": f"train_{i:03d}",
                "time": t.tolist(),
                "inputs": {"level": u.tolist()},
                "targets": {"motion": y.tolist()},
                "covariates": {},
                "auxiliaries": {},
            }
        )
    return rows


def test_constant_input_repeller_and_grid():
    rng = np.random.default_rng(132)
    for p in (
        point(),
        osc.LOW,
        osc.HIGH,
        *rng.uniform(osc.LOW, osc.HIGH, (30, len(osc.NAMES))),
    ):
        for u in (-50.0, -1.0, 0.0, 1.0, 50.0):
            eq = osc.equilibrium(p, u)
            assert abs(eq["x"]) < 1 and eq["trace"] > 0 and eq["determinant"] > 0
            residual = osc.field([eq[k] for k in "mxvy"], u, p)
            np.testing.assert_allclose(residual, 0.0, atol=1e-10)
    raw = prepare(waves())[3][-1]
    curve, gap = osc.checked(raw, point().tolist())
    assert gap < 1.0e-5 and curve[0] == raw.y[0]
    np.testing.assert_allclose(
        curve, osc.replay(raw, point().tolist(), 16), atol=1.0e-6
    )


def test_opposing_directions_interior_and_all_faces():
    rng = np.random.default_rng(318)
    for p in rng.uniform(osc.LOW, osc.HIGH, (80, len(osc.NAMES))):
        u = rng.normal()
        m = rng.uniform(-1, 1) / p[9]
        for face in (-1.0, 1.0):
            fm = osc.field([face / p[9], 0.0, 0.0, 0.0], u, p)
            fx = osc.field([m, face, 0.0, 0.0], u, p)
            fv = osc.field([m, 0.0, face, 0.0], u, p)
            assert fm[0] * face <= 0 and fx[1] * face <= 0 and fv[2] * face < 0
        _, _, _, bias, _ = osc.loop(m, p)
        plus = osc.field([m, 0.1, 0.1, 0], u, p)
        minus = osc.field([m, -0.1, 0.1, 0], u, p)
        assert np.isfinite(bias) and plus[2] > minus[2]
        # Negative feedback can saturate at machine precision.
        delta = osc.field([m, 0.1, -0.1, 0], u, p)[1] - plus[1]
        assert delta >= 0


def test_clock_sign_symmetry_and_level_shift():
    p = point()
    p[8] = 0.0
    home = osc.equilibrium(p, 0.0)
    for amp in [0.1, 1.0, 3.0]:
        hi, lo = (osc.equilibrium(p, u) for u in [amp, -amp])
        assert hi["speed"] == lo["speed"] and hi["x"] == lo["x"] == home["x"]
        assert hi["y"] != lo["y"]
        assert hi["determinant"] == pytest.approx(
            home["determinant"] * hi["speed"] ** 2
        )


def test_start_sensitivities_and_free_replay():
    from scripts.orion_cycles.shoot import Shooting, refine

    data = prepare(waves())[3]
    data[0] = Event(
        *(np.delete(v, [2, 3, 8]) for v in (data[0].t, data[0].u, data[0].y))
    )
    s = Shooting(data)
    p = point()
    for strength in [0.0, 1.5]:
        s.signals[:, 7] = strength
        y, j = s.evaluate(p)
        if not strength:
            manual = np.concatenate([osc.replay(e, p.tolist(), 1)[1:] for e in data])
            np.testing.assert_allclose(y, manual, atol=1.0e-10)
        for h in np.eye(len(p)) * 1.0e-6:
            num = (s.evaluate(p + h)[0] - s.evaluate(p - h)[0]) / 2.0e-6
            np.testing.assert_allclose(
                num, j[:, np.argmax(h)], atol=2.0e-6, rtol=1.0e-5
            )
    record = refine(s, p, [1, 3, 7], 4, 1.5)
    assert not s.signals[:, 7].any()
    assert record["rollout_loss"] == s.loss(record["point"])
    assert record["rollout_loss"] != record["stage_loss"]


def test_source_weight_reset_and_irregular_grid():
    from scripts.orion_cycles.shoot import Shooting, refine

    t = np.array([0.0, 0.01, 0.1, 0.11, 0.4, 0.45])
    rate = 0.74
    signals = [Event(t, np.zeros_like(t), np.ones_like(t) * i) for i in range(2)]
    sim = Shooting(signals)
    r = np.concatenate([a * (-np.expm1(-rate * t[1:])) / rate for a in (2.0, -0.3)])
    exact = np.repeat([2.0, -0.3], len(t) - 1)
    np.testing.assert_allclose(sim.source(r, rate), exact)
    np.testing.assert_allclose(
        sim.source(np.column_stack([r, -r]), rate), np.column_stack([exact, -exact])
    )
    trial = refine(sim, point(), [0, 3], 5, source_weight=0.3)
    assert trial["stage_loss"] > trial["rollout_loss"]
    assert trial["source_weight"] == 0.3


@pytest.fixture
def short(monkeypatch):
    from scripts.orion_cycles import search

    monkeypatch.setattr(
        search,
        "PATHS",
        (
            ("direct", False, -1.0),
            ("synchronize", True, 1.0),
            ("progressive", True, -1.0),
        ),
    )
    monkeypatch.setattr(search, "HORIZON", (0.5, 1.0))
    monkeypatch.setattr(search, "STRENGTH", (0.5, 0.0))
    for name in ("CAP", "POLISH", "FINAL"):
        monkeypatch.setattr(search, name, 2)


def test_path_budget_and_gate(short):
    from scripts.orion_cycles import search

    budgets = {sum(z[1] for z in search.stages(r, True)) for r, _, _ in search.PATHS}
    assert len(budgets) == 1
    e = prepare(waves())[3]
    diagnostics = search.Judge(e)
    p = point()
    check = diagnostics.assess(p)
    assert check["risk"] >= check["nmse"]
    assert check["command_change"] > 0
    p[[7, 8, 16, 18, 19, 20, 21]] = 0.0
    with pytest.raises(ValueError, match="required pathway"):
        diagnostics.certify(p.tolist())
    result = search.choose(e, 0.5, lambda key, fn: fn())
    assert set(result["routes"]) == {"direct", "loss_only", "stable"}
    for route, slot in result["routes"].items():
        assert slot
        picked = next(z for z in result["history"] if z["slot"] == slot)
        assert picked["strength"] == 0 and picked["horizon"] == 1.0
        assert picked["point"][1] == 0.5
        if route == "direct":
            assert picked["path"] == "direct"


def test_source_seed_and_path():
    from scripts.orion_cycles import search

    events = prepare(waves())[3]
    p = search.source_seed(events, search.initial(True, 1.0, 0.5))
    assert ((p >= osc.LOW) & (p <= osc.HIGH)).all()
    assert search.stages("source", True)[0][-1] > 0
    assert all(
        x[2:] == (0.0, 1.0, 0.0)
        for x in [search.stages(r, True)[-1] for r, _, _ in search.PATHS]
    )


def test_standalone_and_resume(tmp_path, short):
    from scripts.orion_cycles import fit, predict

    rows = waves()
    fitted = fit(rows, checkpoint=tmp_path)
    assert fitted == fit(rows, checkpoint=tmp_path)
    request = deepcopy(inputs(rows[1]))
    curve = predict(fitted, request)["motion"]
    assert curve[0] == request["initial"]["motion"]
    assert len(curve) == len(request["time"])
    with pytest.raises(ValueError, match="input-only"):
        predict(fitted, {**request, "targets": rows[1]["targets"]})
    with pytest.raises(ValueError, match="seal"):
        predict({**fitted, "parameters": {}}, request)
    request["inputs"]["level"][-1] += 0.1
    np.testing.assert_allclose(curve[:-1], predict(fitted, request)["motion"][:-1])
    update = deepcopy(rows)
    update[0]["targets"]["motion"][-1] -= 0.01
    with pytest.raises(ValueError):
        fit(update, checkpoint=tmp_path)
    # Even a valid checkpoint in a wrong slot must fail on a partial restart.
    receipt = tmp_path / "comparison.json"
    complete = receipt.read_bytes()
    receipt.unlink()
    slot = tmp_path / "path-0-0.json"
    slot.write_bytes((tmp_path / "path-1-0.json").read_bytes())
    with pytest.raises(ValueError, match="plan differs"):
        fit(rows, checkpoint=tmp_path)
    receipt.write_bytes(complete)
    slot.unlink()
    with pytest.raises(FileNotFoundError):
        fit(rows, checkpoint=tmp_path)
    for e in update:
        e["targets"]["motion"] = e["time"]
    with pytest.raises(ValueError, match="sustained"):
        fit(update, checkpoint=tmp_path / "flat")


def test_panel_checks_and_seals(tmp_path, short):
    from scripts.orion_cycles import panel

    p = tmp_path / "synthetic"
    p.mkdir()
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": waves()}))
    (p / "proposer_prompt.txt").write_text(
        "Driven nonlinear feedback and a signed response."
    )
    root = tmp_path / "eval"
    with pytest.raises(ValueError, match="separate"):
        panel.train(p / "wrong", [p])
    with pytest.raises(ValueError, match="workers"):
        panel.train(root, [p], 5)
    decisions = panel.train(root, [p])
    assert decisions == panel.train(root, [p])
    with pytest.raises(FileNotFoundError):
        panel.score(root, [p])
    forecasts = panel.freeze(root, [p])
    assert forecasts == panel.freeze(root, [p])
    scores = panel.score(root, [p])
    assert scores["cases"][p.name]["summary"]["stable"]["scored"] == len(waves())
    sealed = root / "predictions.json"
    sealed.write_text(sealed.read_text().replace("predicted", "altered"))
    with pytest.raises(ValueError):
        panel.score(root, [p])


def test_shifted_units_role_changes_and_invalid_grids(short, tmp_path):
    from scripts.orion_cycles import fit, predict

    rows = waves()
    copy = deepcopy(rows[::-1])
    for i, r in enumerate(copy):
        r["time"] = [t * 4.0 for t in r["time"]]
        r["inputs"] = {"air": [-2 * x for x in r["inputs"]["level"]]}
        r["targets"] = {"needle": [-8 * x for x in r["targets"]["motion"]]}
        r["trajectory_id"] = f"tr_{i}"
    a = fit(rows, checkpoint=tmp_path / "a")
    b = fit(copy, checkpoint=tmp_path / "b")
    first = predict(a, inputs(rows[2]))["motion"]
    other = predict(b, inputs(copy[-3]))["needle"]
    np.testing.assert_allclose(-8 * np.array(first), other, atol=1.0e-5, rtol=1.0e-6)
    r = deepcopy(inputs(rows[0]))
    r["time"][1] = r["time"][0]
    with pytest.raises(ValueError, match="increasing"):
        predict(a, r)
    r = deepcopy(inputs(rows[0]))
    r["inputs"]["level"][-1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        predict(a, r)
