"""Check deployed and initialization sensitivities against independent solutions."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths.graph import Flow, Model
from scripts.feedback_paths.integrate import (
    Data,
    Field,
    Integrator,
    Mesh,
    domain_errors,
    local_kernel,
    shape,
)
from scripts.feedback_paths.questions import FUNCTIONS
from tests.test_feedback_paths_campaign import brief
from tests.test_rivals_routes import data


def fixture(form="sat"):
    b = brief()
    m = Model(
        ("stock", "zero"),
        (
            Flow(("+z1",), "level", ("u1",)),
            Flow(("+z2", "-z1"), "level", ("z1",)),
            Flow(("-z2", "+y1"), form, ("z2", "y1")),
            Flow(("-y1",), "level", ("y1",)),
            Flow(("+z1",), "level", ("y1",)),
        ),
    )
    f = Field.build(b, m)
    z = Data.prepare(b, data(b.task)[:2])
    p = np.array([0.02, 0.12, 0.19, 0.1, 0.01, *([0.47] if f.widths else []), 1.2])
    return f, z, p


@pytest.mark.parametrize("form", FUNCTIONS)
def test_coupled_derivatives_and_shared_start(form):
    f, z, p = fixture(form)
    sim = Integrator(f, z.mesh, 2, tangent=True)
    for run in [sim.run, local_kernel(sim, z)]:
        x, j = run(p)
        for h in np.eye(f.count):
            diff = (run(p + h * 1e-6)[0] - run(p - h * 1e-6)[0]) / 2e-6
            np.testing.assert_allclose(j @ h, diff, atol=1e-6, rtol=3e-6)
    x, _ = sim.run(p)
    d = f.slopes(x, z.mesh.batch.right, p)
    assert d.shape == (3, 5, 60)
    np.testing.assert_allclose(d[1, 0], 0.01)
    np.testing.assert_allclose(d[1, 3], 0.02)
    assert not np.allclose(x, local_kernel(sim, z)(p)[0])
    assert np.all(np.isfinite(shape(form, np.array([-1, 0, 1]), 1.0, np)))


def test_against_independent_ivp_without_poststart_observations():
    f, z, p = fixture()
    b = brief()
    requests = [inputs(r) for r in data(b.task)[:2]]
    mesh = Mesh.build(b, z.info, requests)
    x, dense = Integrator(f, mesh, 16).run(p)
    got = mesh.outputs(x, requests, ["position"])
    assert not domain_errors(f, mesh, dense, p)
    for request, result in zip(requests, got, strict=True):
        ts = np.array(request["time"]) / z.info["duration"]
        u = np.array(request["inputs"]["drive"]) / z.info["scale"]["drive"]
        initial = request["initial"]["position"] / mesh.unit[0]

        def rates(t, v, u=u, ts=ts):
            a, b, c = v
            flux = p[2] * c * a / (p[5] + abs(c))
            flow = p[1] * b
            return (
                flux - p[3] * a,
                p[0] * np.interp(t, ts, u) + p[4] * a - flow,
                flow - flux,
            )

        sol = solve_ivp(
            rates,
            (0.0, ts[-1]),
            (initial, p[-1], 0.0),
            t_eval=ts,
            atol=1e-12,
            rtol=1e-11,
            max_step=0.08,
        )
        np.testing.assert_allclose(
            result["position"], sol.y[0] * mesh.unit[0], atol=5e-7
        )
    with pytest.raises(ValueError, match=r"schedule|readings"):
        Mesh.build(b, z.info, [requests[0] | {"targets": {}}])
    dense[1, 6] = -20
    assert domain_errors(f, mesh, dense, p) == ["domain z1"]
