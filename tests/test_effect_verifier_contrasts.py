"""Independent analytic controls for cancellation, sign and return after a step."""

import casadi as ca
import numpy as np

from scripts.effect_verifier import checks, language
from scripts.feedback_paths.audit import Profile
from scripts.mechanism_effects import measure, routes, system, variations


def run(matrix, loading):
    """Start at the origin. Apply one sustained displacement in dimensionless units."""
    t = np.linspace(0, 6, 121)
    d = np.diff(t)
    n = len(matrix)
    x, u = ca.SX.sym("x", n), ca.SX.sym("u")
    rhs = ca.DM(matrix) @ x + ca.DM(loading) * u
    m = system.System(
        ("y1",),
        ("u1",),
        x,
        u,
        rhs,
        None,
        np.zeros((n, 1)),
        np.zeros((1, len(d))),
        np.zeros((1, len(d))),
        np.array([len(d)]),
        d,
        8,
    )
    low = variations.integrate(m, 8)
    high = variations.integrate(m, 16)
    gap = max(
        float(measure.changes(getattr(low, name), getattr(high, name)).max())
        for name in (*measure.OBSERVED, *measure.RELEASED)
    )
    assert gap < measure.MESH
    info = measure.report(m, measure.Pair(low, high, 0.0, 16, gap), None)
    parts = routes.split(m, None, 16)
    z = tuple(f"z{i}" for i in range(1, n))
    nodes = ("y1", *z)
    active = {
        (src, dst): "+" if c > 0 else "-"
        for dst, row, gain in zip(nodes, matrix, loading, strict=True)
        for src, c in zip((*nodes, "u1"), (*row, gain), strict=True)
        if c
    }
    profile = Profile(z, set(active), active, set(), [])
    obj = checks.Model(profile, None, [], set(), {}, info, parts)

    def verify(k, mode="effects"):
        return checks.assess(obj, language.Atom("u1", "y1", k), "required", mode)

    return t[1:], high, verify


def test_parallel_paths_do_not_prove_a_nonzero_combined_contribution():
    _, h, verify = run([[-1, 1, -1], [0, -1, 0], [0, 0, -1]], [0, 1, 1])
    np.testing.assert_allclose(h.free, 0, atol=1e-12)
    assert verify("positive_relay", "routes")["status"] == "consistent"
    assert verify("negative_relay", "routes")["status"] == "consistent"
    combined = verify("upstream")
    assert combined["status"] == "unresolved"
    assert combined["positive"]["effect"]["bound"] == "zero"


def test_hidden_rate_can_be_negative_while_the_level_is_higher():
    t, h, verify = run([[-1, 1], [0, -1]], [1, -1])
    np.testing.assert_allclose(h.via[0, 1, :-1], np.exp(-t) - 1, atol=1e-11)
    np.testing.assert_allclose(h.free[0, 0, :-1], t * np.exp(-t), atol=1e-11)
    assert verify("higher_level")["status"] == "consistent"
    assert verify("negative_relay")["status"] == "consistent"
    assert verify("exclusive_relay")["veto"]


def test_persistent_opposition_can_have_no_return_toward_baseline():
    t, h, verify = run([[-1, 1], [-2, -4]], [1, 0])
    free = h.free[0, 0, :-1]
    np.testing.assert_allclose(
        free, 2 / 3 - np.exp(-2 * t) + np.exp(-3 * t) / 3, atol=2e-11
    )
    np.testing.assert_allclose(
        h.contrast[0, 0, :-1], -((1 - np.exp(-t)) ** 3) / 3, atol=2e-11
    )
    assert np.all(np.diff(free) > 0)
    assert verify("opposition")["status"] == "consistent"
    assert verify("adaptation")["status"] == "unresolved"
