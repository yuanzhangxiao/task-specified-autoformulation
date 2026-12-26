"""Numerical and causal checks for a transformed integral balance."""

from dataclasses import asdict, replace
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.feedback_paths.integrate import Data
from scripts.process_evidence.coordinates import Link, Solver, replay, simulate
from tests.test_feedback_paths_campaign import brief
from tests.test_rivals_grammar import problem


def single():
    b = brief()
    fields = problem(
        ["drive"],
        ["position"],
        [{"source": "drive", "target": "position", "kind": "delayed_path"}],
    ).model_dump(mode="json")
    fields["channels"][0]["domain"] = "positive"
    return replace(b, task=type(b.task).model_validate(fields))


def varying():
    rows = []
    for j in range(2):
        t = np.linspace(0, 3, 40 + j * 10)
        rows.append(
            {
                "trajectory_id": f"train_{j}",
                "time": t.tolist(),
                "inputs": {"drive": (0.3 * j + np.sin(t)).tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {"position": (2 + j * 0.25 + 0.1 * np.cos(t)).tolist()},
            }
        )
    b = single()
    return b, rows, Data.prepare(b, rows)


@pytest.mark.parametrize(
    ("link", "mode", "power"),
    [
        ("linear", "level", "linear"),
        ("log", "sat", "quadratic"),
        ("odds", "log", "mixed"),
        ("linear", "tanh", "cubic"),
        ("odds", "ratio", "linear"),
        ("log", "asinh", "linear"),
    ],
)
def test_total_derivative_covers_static_starts_and_output(link, mode, power):
    b, _, d = varying()
    spec = Link(link, mode, power, 1.0, "u1", "y1")
    p = np.full(len(spec.names), 0.2)
    p[2] = -0.33
    engine = Solver(b, spec, d.mesh, 4, tangent=True)
    y, jac = engine.run(p)
    fine = Solver(b, spec, d.mesh, 4)
    assert y.shape == d.reference.shape
    np.testing.assert_allclose(y, fine.run(p)[0], atol=3.0e-10)
    for unit in np.eye(len(p)):
        dy = (fine.run(p + unit * 1.0e-6)[0] - fine.run(p - unit * 1.0e-6)[0]) / 2.0e-6
        np.testing.assert_allclose(jac @ unit, dy, atol=1e-7, rtol=1.0e-5)
    one = spec.check(p)
    assert type(spec.equilibrium(one)) is bool
    np.testing.assert_allclose(spec.read(0, 0.1, 0.32, 0.1, one), 0.32)
    assert Link.restore(b, asdict(spec)) == spec


def test_scalar_rollout_linear_analytic_and_schedule_only():
    b, rows, d = varying()
    spec = Link("linear", "level", "linear", 1.0, "u1", "y1")
    p = np.array([0.1, 0.2, -0.05])
    x, check = replay(b, spec, d.mesh, p)
    assert not check["issues"] and spec.equilibrium(spec.check(p))
    m = d.mesh.batch
    for v, u, u0 in zip(
        np.split(x[0], np.cumsum(m.sizes)[:-1]), rows, m.initials[0], strict=True
    ):
        t = np.array(u["time"]) / d.info["duration"]
        drive = np.array(u["inputs"]["drive"]) / d.info["scale"]["drive"]
        k = 0.0
        sol = []
        for j, (a, end) in enumerate(pairwise(t)):
            model = solve_ivp(
                lambda now, z, u0=u0, t=t, drive=drive: p[0]
                - p[1] * (u0 + z + p[2] * (np.interp(now, t, drive) - drive[0])),
                (a, end),
                [k],
                rtol=1e-11,
                atol=1e-12,
            )
            k = model.y[0, -1]
            sol.append(u0 + k + p[2] * (drive[j + 1] - drive[0]))
        np.testing.assert_allclose(v, sol, atol=3.0e-8)
    record = {
        "option": {"readout": asdict(spec)},
        "result": {"theta": p.tolist(), "issues": []},
    }
    with pytest.raises(ValueError):
        simulate(b, d.info, record, rows[0])
    with pytest.raises(ValueError, match="Out of range"):
        spec.check(np.array([1, -1, 1]))
    with pytest.raises(ValueError):
        replace(spec, drive="arbitrary")
    wrong = Link("odds", "level", "linear", 0.01, "u1", "y1")
    assert replay(b, wrong, d.mesh, np.r_[p, 0.01])[0] is None
