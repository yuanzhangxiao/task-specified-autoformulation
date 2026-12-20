import numpy as np
import pytest

from scripts.orion_cycles import model as loop
from scripts.response_windows import refit
from scripts.response_windows.loss import Aligned, build

pytest.importorskip("casadi")
from tests.test_orion_cycles import point, waves


def test_comparisons():
    base = {
        "aligned": [True, False],
        "level": 1,
        "sem": 0.2,
        "prefix": 2,
        "stress": {"risk": 2},
    }
    trial = base | {"aligned": [True, True], "level": 1.1, "prefix": 1}
    assert refit.judge_one(base, trial, "prefix", 0.5)["accept"]
    assert not refit.judge_one(base, trial, "level", 0)["accept"]
    for values in [
        {"aligned": [False, True]},
        {"level": 1.3},
        {"prefix": 2.1},
        {"stress": {"risk": 2.5}},
    ]:
        assert not refit.judge_one(base, trial | values, "prefix", 0.5)["accept"]


def common():
    rows = waves()
    for e in rows:
        e["targets"]["motion"][0] = 0.3
    return rows


def test_sparse_fit_with_fixed_decay():
    data = loop.prepare(common())[-1]
    op = build([Aligned(e.t, e.u, e.y) for e in data])
    sim = refit.Shooting(data, 2)
    p = point()
    free = [i for i in range(len(p)) if i != 1]
    start = sim.evaluate(p)[0] - sim.y
    cost = sim.loss(p) + 0.2 * np.linalg.norm(op.prefix @ start) ** 2
    sol = refit.optimize(sim, op, p, free, "prefix", 0.2, 4)
    assert sol["cost"] <= cost + 1e-10
    assert sol["point"][1] == p[1]
    with pytest.raises(ValueError):
        refit.optimize(
            sim,
            build([Aligned(e.t, e.u, e.y) for e in data[::-1]]),
            p,
            free,
            "prefix",
            0.2,
            2,
        )


def test_three_tiny_paths(monkeypatch):
    monkeypatch.setattr(refit, "STAGES", ((2, 2),))
    rows = common()
    src, target, scales, raw = loop.prepare(rows)
    obs, orientation = loop.phase._oriented(raw)
    p = point()
    per = [np.mean((loop.checked(e, p)[0][1:] - e.y[1:]) ** 2) for e in obs]
    parent = loop._seal(
        {
            "input": src,
            "target": target,
            "orientation": orientation,
            "training_nmse": float(np.mean(per)),
            "parameters": dict(zip(loop.NAMES, p.tolist(), strict=True)),
            "scales": scales,
            "work": {},
            "protocol": loop.VERSION,
            "equations": loop.equations(),
        }
    )
    result = refit.compare(rows, parent, lambda k, fn: fn())
    assert set(result["work"]) == set(refit.ARMS) and all(
        s == 2 for s in result["work"].values()
    )
    assert "level-2" in result["trials"]
    assert result["pairs"]
    with pytest.raises(ValueError):
        refit.compare(rows, parent | {"input": "no"}, lambda k, fn: fn())
