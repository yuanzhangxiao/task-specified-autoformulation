"""Independent checks for the integral profile used only to initialize proposals."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.graph_completion.project import Fit, Samples, mixed, monomial
from tests.test_protected_functions_routes import matched_problem


def test_gaussian_quadrature_and_exact_linear_memory_resets():
    obs = Samples(matched_problem()[0].data)
    r = 0.63
    dt = obs.dt
    driver = np.tile(np.array([[0.0], [1.0]]), (1, len(dt)))
    z = obs.history(driver, r, initial=2.0)
    i = np.flatnonzero(obs.t.data.mesh.batch.reset)
    for n, f in enumerate([(1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2]):
        w = r * dt[i]
        np.testing.assert_allclose(
            z[n, i], 2 * np.exp(-w * f) + f + (np.exp(-w * f) - 1) / w
        )
    with pytest.raises(ValueError):
        obs.history(driver.T, r)
    v = obs.columns({}, [("u1", "u2"), ("u1", "u1", "u1")])
    a, b = obs.sides["u1"]
    c, d = obs.sides["u2"]
    np.testing.assert_allclose(
        v[:, 0],
        (2 * a * c + b * c + a * d + 2 * b * d) / 6 * dt * obs.weight,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        v[:, 1], (a + b) * (a * a + b * b) / 4 * dt * obs.weight, atol=1e-15
    )
    for mixture in mixed(["u1", "u2"]):
        x = sum(c * obs.sides[k] for k, c in mixture)
        np.testing.assert_allclose(
            obs.history(x, r),
            sum(c * obs.history(obs.sides[k], r) for k, c in mixture),
            atol=1e-13,
        )


def test_support_recovery_and_omission():
    obs = Samples(matched_problem()[0].data)
    terms = [("y1",), ("u1", "u1"), ("u2",), ("u1", "u2"), ("u2", "u2")]
    initial = replace(obs)
    initial.y["y1"][:] = obs.columns({}, terms) @ np.array([-0.3, 1.4, 0.0, 0.0, 0.0])
    eq = Fit(initial, "y1", {}, terms)
    for removal in [0, 2]:
        path = list(eq.ladder([0], 4, removals=removal))
        good = min(path, key=lambda q: len(q.terms) if q.error < 1e-10 else 999)
        assert set(good.terms) == set(terms[:2])
        np.testing.assert_allclose(good.gains, [-0.3, 1.4], atol=1e-6)
    with pytest.raises(ValueError):
        list(eq.ladder([1, 1], 2))
    with pytest.raises(ValueError):
        monomial({}, ())
