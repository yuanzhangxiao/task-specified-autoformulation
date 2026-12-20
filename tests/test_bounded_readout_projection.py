"""Check a constrained separable least-squares step against independent fits."""

import numpy as np
import pytest
from scipy.optimize import minimize

from scripts.bounded_readout import projection as projection


def test_polygon_infeasible_and_singleton():
    limits = [(-1.0, 1.0), (0.3, 1.0)]
    with pytest.raises(projection.Infeasible):
        projection.Polygon(limits, (-1.01, 1.0))
    problem = projection.Polygon(limits, (-1, 1))
    ans = problem.solve(np.eye(2), np.array([-1.0, 0.0]))
    assert np.allclose(ans.coefficients, [0.0, 1.0])
    assert ans.tangent.shape == (2, 0)
    with pytest.raises(ValueError):
        projection.Polygon(limits, (2.0, 1.0))


@pytest.mark.parametrize("span", [None, (-0.7, 1.3), (0.1, 1.2)])
def test_optimum_and_derivative_on_faces(span):
    rng = np.random.default_rng(44)
    poly = projection.Polygon([(-0.6, 0.5), (0.1, 1.4)], span)
    for _ in range(18):
        u = rng.normal(size=(40, 2))
        hint = 2 * rng.normal(size=2)
        obs = u @ hint + rng.normal(size=len(u))
        delta = rng.normal(size=(len(u), 3))

        def projected_at(step, m=u, rhs=obs, d=delta):
            a = m.copy()
            a[:, 1] += d @ step
            return projection.profile(poly, a, -rhs, d)

        b, r, j = projected_at(np.zeros(3))
        assert (poly.normal @ b <= poly.maxima + 1.0e-10).all()
        result = minimize(
            lambda x, a=u, y=obs: np.sum((a @ x - y) ** 2),
            np.array([0.0, 1.35]),
            method="SLSQP",
            constraints=[
                {"type": "ineq", "fun": lambda x: poly.maxima - poly.normal @ x}
            ],
            options={"ftol": 1.0e-10},
        )
        assert r @ r == pytest.approx(result.fun, rel=1.0e-6)
        for k, v in enumerate(np.eye(3)):
            h = 1.0e-6
            diff = (projected_at(v * h)[1] - projected_at(-v * h)[1]) / (2 * h)
            np.testing.assert_allclose(diff, j[:, k], atol=1.0e-6)


def test_flat_problem():
    region = projection.Polygon([(-1.0, 1.0), (0.1, 1.0)])
    fitted = region.solve(np.zeros((3, 2)), np.ones(3))
    assert np.isclose(fitted.residual @ fitted.residual, 3.0)
    assert (region.normal @ fitted.coefficients <= region.maxima).all()
