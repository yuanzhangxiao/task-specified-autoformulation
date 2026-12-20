"""Independent signed, irregular synthetic waveforms. No benchmark fixtures."""

import numpy as np
import pytest

from scripts.orion_cycles import oscillator as base
from scripts.orion_cycles.search import initial
from scripts.orion_feedback.data import Event
from scripts.orion_memory import dynamics as dyn
from scripts.orion_memory.shoot import Shooting

pytest.importorskip("casadi")


def samples():
    t = np.linspace(0, 8, 63)
    return [
        Event(t, np.sin(t * r) * r, np.full_like(t, i * 0.1))
        for i, r in enumerate((0.0, 0.4, -0.7, 1.0, -1.1, 0.6))
    ]


def point():
    return np.r_[initial(False, 1, 0.42), 0.77, 1.3]


@pytest.mark.parametrize("edge", dyn.EDGES)
def test_endpoints_and_tangents(edge):
    events = samples()[:2]
    p = point()
    sim = Shooting(events, edge)
    y, j = sim.evaluate(p)
    z = np.concatenate([dyn.replay(e, p, edge, 1)[1:, -1] for e in events])
    np.testing.assert_allclose(y, z, atol=1.0e-10)
    for i in [0, 10, 18, 22, 23]:
        h = np.eye(len(p))[i] * 1.0e-6
        fd = (sim.evaluate(p + h)[0] - sim.evaluate(p - h)[0]) / 2.0e-6
        np.testing.assert_allclose(j[:, i], fd, atol=2.0e-6, rtol=1.0e-5)
    p[-1] = 0
    y, j = sim.evaluate(p)
    np.testing.assert_array_equal(j[:, -2], 0)
    z = np.concatenate([base.replay(e, p[:-2], 1)[1:] for e in events])
    np.testing.assert_allclose(y, z, atol=1.0e-10)


def test_limits_and_explicit_graph():
    p = point()
    rng = np.random.default_rng(51)
    for edge in dyn.EDGES:
        eq = dyn.equations(edge)
        assert "lag_rate" in eq["dh/ds"] and "h=0" in eq["initial"]
        assert sum("+L" in z or "tanh(L)" in z for z in eq.values()) == 1
        for _ in range(8):
            p = rng.uniform(dyn.LOW, dyn.HIGH)
            u = rng.normal()
            m, x, v, h, y = rng.uniform(-1, 1, 5)
            m /= p[9]
            for face in (-1.0, 1.0):
                assert face * dyn.field((m, face, v, h, y), u, p, edge)[1] <= 0
                assert face * dyn.field((m, x, face, h, y), u, p, edge)[2] < 0
            fixed = base.equilibrium(p, u)
            m = fixed["m"]
            h = {"store": m, "intensity": m * m, "change": 0.0}[edge.split("-")[0]]
            z = [m, fixed["x"], fixed["v"], h, fixed["y"]]
            np.testing.assert_allclose(dyn.field(z, u, p, edge), 0.0, atol=1.0e-9)
    with pytest.raises(ValueError, match="Unknown memory"):
        dyn.equations("unknown")


def test_contradictory_group_directions_and_low_residual_gate():
    from scripts.orion_memory.screen import rank, transfer

    b = [slice(i, i + 1) for i in range(4)]
    groups = [0, 0, 1, 1]
    assert not transfer(np.array([1.0, 1.0, -1.0, -1.0]), np.ones(4), b, groups)[
        "eligible"
    ]
    assert transfer(np.ones(4), np.ones(4), b, groups)["eligible"]
    p = point()[:-2]
    obs = [Event(e.t, e.u, base.replay(e, p, 1)) for e in samples()]
    assert not rank(obs, p, list(range(len(p))))["proposals"]


def test_gain_screen_on_planted_edge():
    from scripts.orion_memory.screen import rank

    # Two independently modulated pulse trains and signed sinusoids.
    p = point()
    p[-2:] = [p[0] * 0.5, 1.1]
    obs = [
        Event(e.t, e.u, dyn.replay(e, p, "store-production", 2)[:, -1])
        for e in samples()
    ]
    result = rank(obs, p[:-2], [10, 11])
    assert len(result["proposals"]) == 36
    assert "store-production" in [row["edge"] for row in result["chosen"]]


def test_wave_and_contrast_guards_detect_new_damage():
    from scripts.orion_memory.protect import Guard

    data = samples()
    e0 = data[0]
    e1 = Event(e0.t, data[1].u, np.sin(e0.t))
    ref = np.r_[e0.y[1:], e1.y[1:]]
    g = Guard([e0, e1], ref)
    assert len(g.constraints) == 1 and g.check(ref)["passed"]
    loss = g.check(-ref)
    assert loss["lost_pairs"] == [[0, 1]] and loss["regressions"] == [1]
    jac = np.column_stack([np.sin(e0.t[1:]), np.cos(e0.t[1:])])
    jac = np.vstack([jac, jac])
    res = ref + 0.5
    extra, grad = g.penalty(res, jac)
    for i in range(2):
        np.testing.assert_allclose(
            g.penalty(res + jac[:, i] * 1e-6, jac)[0] - extra,
            grad[:, i] * 1e-6,
            atol=1e-11,
        )


def test_refit_and_qualified_replay():
    from scripts.orion_memory.protect import Guard, Review
    from scripts.orion_memory.search import optimize

    p = point()
    edge = "change-clock"
    data = [Event(e.t, e.u, dyn.replay(e, p, edge, 2)[:, -1]) for e in samples()]
    y = np.concatenate([base.replay(e, p, 1)[1:] for e in data])
    guard = Guard(data, y)
    start = p.copy()
    start[-1] *= 0.75
    result = optimize(data, edge, start, [22, 23], 15, guard)
    assert result["objective"] < 1.0e-10
    assert result["point"][-1] == pytest.approx(p[-1], abs=0.01)
    judge = Review(data, edge)
    assert judge.assess(result["point"])["nmse"] < 1.0e-9
    assert judge.certify(result["point"], guard)["fine_gap"] < 1.0e-5


def signals():
    """Independent chirped readout. The names and ordering have no semantic role."""
    t = np.linspace(0.0, 9.0, 55)
    result = []
    for k, amp in enumerate((0.0, 0.0, 0.5, 0.6, -0.35, -0.85)):
        u = amp * np.sin(t * 0.82) ** 3
        y = (
            np.sin(2 * t + 0.5 * u)
            + 0.3 * np.cos(t * 3 + u)
            + 0.05 * k * np.exp(-0.34 * t)
        )
        result.append(
            {
                "trajectory_id": f"train_{k:03d}",
                "time": t.tolist(),
                "inputs": {"drive": u.tolist()},
                "targets": {"dial": y.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return result


@pytest.fixture
def short(monkeypatch):
    from scripts.orion_cycles import search as parent
    from scripts.orion_memory import search

    monkeypatch.setattr(parent, "PATHS", (("direct", False, -1.0),))
    monkeypatch.setattr(parent, "HORIZON", (1.0,))
    for m in ("FINAL", "CAP", "POLISH"):
        monkeypatch.setattr(parent, m, 2)
    monkeypatch.setattr(search, "CAP", 3)
    monkeypatch.setattr(search, "BRANCHES", 1)


def test_renamed_transfer_and_preflight(short, tmp_path):
    from copy import deepcopy

    from autoformalism.research.integrated_forecast import inputs
    from scripts.orion_memory import fit, predict
    from scripts.orion_memory.model import comparison

    a = signals()
    b = deepcopy(a[::-1])
    for i, row in enumerate(b):
        row["trajectory_id"] = f"different{i}"
        row["inputs"] = {"gear": [-2 * x for x in row["inputs"]["drive"]]}
        row["targets"] = {"reading": [-4 * x for x in row["targets"]["dial"]]}
        row["time"] = [2 * x for x in row["time"]]
    path = tmp_path / "from_scratch"
    fitted = fit(a, checkpoint=path)
    assert fitted == fit(a, checkpoint=path)
    assert fitted == fit(
        a, checkpoint=tmp_path / "prior", parent_checkpoint=path / "baseline"
    )
    with pytest.raises(ValueError, match="Incompatible parent"):
        fit(b, checkpoint=tmp_path / "mixed", parent_checkpoint=path / "baseline")
    renamed = fit(b, checkpoint=tmp_path / "new")
    first = predict(fitted, inputs(a[2]))["dial"]
    second = predict(renamed, inputs(b[-3]))["reading"]
    np.testing.assert_allclose(first, np.array(second) / -4, atol=1.0e-7)
    models = comparison(a, checkpoint=path)["models"]
    for m in models.values():
        if "failure" in m:
            continue
        req = inputs(a[3])
        y = predict(m, req)["dial"]
        assert y[0] == a[3]["targets"]["dial"][0]
        with pytest.raises(ValueError, match="input-only"):
            predict(m, a[3])
        with pytest.raises(ValueError, match="seal"):
            predict({**m, "parameters": {}}, req)
    (path / "solve-0-0.json").write_bytes((path / "screen-0.json").read_bytes())
    with pytest.raises(ValueError, match="Modified"):
        fit(a, checkpoint=path)


def test_training_only_panel(tmp_path, short):
    import json

    from scripts.orion_memory import panel

    p = tmp_path / "unit"
    p.mkdir()
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": signals()}))
    (p / "proposer_prompt.txt").write_text(
        "Continuous signed command and nonlinear feedback."
    )
    root = tmp_path / "panel"
    primary = panel.train(root, [p])
    assert primary == panel.train(root, [p])
    with pytest.raises(FileNotFoundError):
        panel.score(root, [p])
    assert panel.freeze(root, [p]) == panel.freeze(root, [p])
    scores = panel.score(root, [p])
    assert scores["cases"]["unit"]["summary"]["automatic"]["scored"] == 6
    assert scores == panel.score(root, [p])
    f = root / "predictions.json"
    f.write_text(f.read_text().replace("predicted", "modified"))
    with pytest.raises(ValueError, match="digest differs"):
        panel.score(root, [p])
