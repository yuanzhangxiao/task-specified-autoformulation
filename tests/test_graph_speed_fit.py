"""Compare fitting objective derivatives and the score reported externally."""

import numpy as np
import pytest

from scripts.forecast_all import score
from scripts.graph_speed import fit
from scripts.graph_speed.solver import Solver
from tests.test_graph_speed_solver import example


def sample(kind):
    g, r = example(kind)
    second = {**r, "time": r["time"][:-6]}
    second["inputs"] = {k: v[:-6] for k, v in r["inputs"].items()}
    second["auxiliaries"] = {k: v[:-6] for k, v in r["auxiliaries"].items()}
    requests = [r, second]
    point = g.init(1)
    point[-1] = -0.55
    changes = [g.candidates()[0]]
    y = Solver(g, requests, changes, tangent=False).predict(point)
    rows = [
        {
            **{k: v for k, v in t.items() if k != "initial"},
            "targets": w,
            "trajectory_id": f"train_{i:03d}",
        }
        for i, (t, w) in enumerate(zip(requests, y, strict=True))
    ]
    return g, rows, score._scales(rows), changes


@pytest.mark.parametrize("kind", ["compact", "cycle", "oscillator"])
def test_original_score_and_direction(kind):
    g, rows, sd, changes = sample(kind)
    screen = fit.screen(g, rows, sd)
    obj = fit.Residual(g, rows, sd, changes)
    a = g.init(1)
    v = obj.residual(a)
    j = obj.jac(a.copy())
    assert obj.calls == 1
    assert v @ v == pytest.approx(screen["loss"])
    errors = [
        score.error(r, {"status": "forecast", "predicted": y, "warnings": []}, sd)[
            "nmse"
        ]
        for r, y in zip(rows, obj.solver.predict(a), strict=True)
    ]
    assert np.mean(errors) == pytest.approx(screen["loss"])
    step = np.random.default_rng(21).normal(size=len(a))
    df = (obj.residual(a + 1e-6 * step) - obj.residual(a - 1e-6 * step)) / 2e-6
    np.testing.assert_allclose(df, j @ step, rtol=3e-5, atol=1e-7)
    out = fit.optimize(g, rows, sd, changes, [(1, 5)])
    assert out["iterations"][0]["calls"] <= 5
    assert out["iterations"][0]["nmse"] < v @ v
    with pytest.raises(ValueError, match="scales"):
        fit.Residual(g, rows, dict.fromkeys(sd, 0.0), changes)
