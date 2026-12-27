"""Apply the same clamp to a direct rate and a purely algebraic observation."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.feedback_paths import audit, integrate
from scripts.flow_verifier import actors, clamp, observation
from scripts.mechanism_effects.system import System
from tests.test_flow_verifier_clamp import panel, system


def declared(t, sign):
    y = t.data.mesh
    x, u = ca.SX.sym("state", 1), ca.SX.sym("u", 2)
    b = y.batch
    return System(
        t.brief.y,
        t.brief.u,
        x,
        u,
        u[0] - x,
        sign * (u[0] - x),
        np.zeros((1, 2)),
        b.left,
        b.right,
        b.sizes,
        b.delta,
        integrate.FINE,
    )


def level(t):
    p = audit.Profile(("z1",), set(), {}, None, [])
    return actors.Realization(p, t.brief.y, None, (), frozenset(), None, "level")


@pytest.mark.parametrize("sign", [1, -1])
def test_single_dynamic_state_and_observation_map(sign):
    t = panel()
    _, s = system(t)
    m = t.data.mesh
    assert t.data.info["duration"] == 1
    sim = observation.Field.bind(declared(t, sign), m, level(t))
    ref = np.zeros((2, 61))
    k = np.arange(1, 61)
    ref[0, 1:] = sign * (np.exp(1 - k) - np.exp(-k))
    initial = observation.solve(sim, *observation.kernels(sim, ("z1",)), s, "y1", 8)
    assert initial[0].values[1] == pytest.approx(ref[0], abs=1e-6)
    ref[0] = initial[0].values[1]
    result = observation.simulate(sim, s, ("z1",), "y1", ref)
    out = result[0]
    assert not any(out.paths.issues)
    assert out.paths.values[2, 1:] == pytest.approx(np.ones(60) * sign)
    assert clamp.witness(out.paths.values, s.pairs[0], out.error, sign)["pass"]
    other = replace(sim.system, start=np.array([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="initial"):
        observation.simulate(replace(sim, system=other), s, ("z1",), "y1", ref)
    with pytest.raises(ValueError, match="Mismatch"):
        observation.simulate(sim, s, ("z1",), "y1", ref + 0.1)


def test_projection_uses_same_kernel_as_typed_rate():
    t = panel()
    f, s = system(t)
    m = t.data.mesh
    p = np.ones(5)
    base = clamp.simulate(f, m, p, s, ("z1",), "y1")
    typed = declared(t, 1)
    x = ca.SX.sym("coordinates", 2)
    system2 = replace(
        typed,
        x=x,
        observation=None,
        rhs=f.rhs(x, typed.signals, p),
        start=np.zeros((2, 2)),
    )
    field = observation.Field.bind(system2, m, replace(level(t), endpoint="rate"))
    y = integrate.Integrator(f, m, 8).run(p)[0][0].reshape((2, -1))
    ref = np.column_stack((np.zeros(2), y))
    actual = observation.simulate(field, s, ("z1",), "y1", ref)
    assert actual[0].paths.values == pytest.approx(base.held[0])
    assert not any(actual[0].paths.issues)


def test_clamp_invalid_for_one_actor_is_local_to_that_actor():
    p = observation.Paths(np.zeros((4, 3)), ("", "", "", "outside_output_domain"))
    result = observation.compare(p, p, 1, 16, p.values[:2])
    assert result.paths.issues[:3] == ("", "", "")
    assert result.paths.issues[3]
    with pytest.raises(ValueError):
        observation.compare(p, p, 1, 16, p.values)
