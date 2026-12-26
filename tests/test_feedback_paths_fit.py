"""Recover a synthetic, damped, partially observed two-state device."""

import numpy as np
import pytest
from scipy.signal import lsim

from scripts.feedback_paths import fit
from scripts.feedback_paths.graph import Flow, Model
from scripts.feedback_paths.integrate import Data
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_integrate import fixture


def oscillator():
    t = np.linspace(0, 60, 201)
    rows = []
    for i in range(3):
        u = np.sin((0.3 + 0.05 * i) * t)
        m = ([-0.4, -0.5], [0.25, -0.2])
        sys = (m, [[0.2], [0.0]], [[1.0, 0.0]], [[0.0]])
        _, y, _ = lsim(sys, u, t, X0=[0.1 * i, 0.0])
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "inputs": {"drive": u.tolist()},
                "auxiliaries": {"load": u.tolist()},
                "targets": {"position": y.tolist()},
                "covariates": {},
            }
        )
    model = Model(
        ("zero",),
        (
            Flow(("+y1",), "level", ("u1",), True),
            Flow(("-y1",), "level", ("y1",)),
            Flow(("+y1",), "level", ("z1",), True),
            Flow(("+z1",), "level", ("y1",)),
            Flow(("-z1",), "level", ("z1",)),
        ),
    )
    return rows, model


def test_under_budget_recovery_with_a_real_return_loop():
    r, m = oscillator()
    d = Data.prepare(brief(), r)
    result = fit.train(brief(), d, m, 0)
    assert not result["issues"]
    assert result["work"]["audits"] == 2
    assert result["work"]["local"] + result["work"]["rollout"] <= fit.LIMIT
    assert result["loss"] < 1e-7
    assert {f["sign"] for f in result["edges"] if f["target"] == "z1"} == {"+", "-"}
    assert result == fit.train(brief(), d, m, 0)


def test_shape_and_instability_checks():
    f, z, p = fixture()
    with pytest.raises(ValueError, match="parameter"):
        fit.check(f, z.mesh, p[:-1])
    with pytest.raises(ValueError, match="start"):
        fit.initialize(f, z, 2)
    corrupt = p.copy()
    corrupt[-1] = -1.0
    _, rep = fit.check(f, z.mesh, corrupt)
    assert "domain z1" in rep["issues"]

    def invalid(_p):
        return np.full((3, 60), np.nan), np.zeros((3, 60, f.count))

    trial = fit.Objective(f, z, invalid, 3)
    trial.solve(*fit.initialize(f, z, 0))
    assert trial.best.theta is None
    assert 0 < trial.best.bad == trial.best.calls <= 3
