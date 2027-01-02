from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.graph_completion import offers
from scripts.guarded_completion import gram
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features, fit, proof
from scripts.robust_transfer import solver
from tests.test_graph_completion_numeric import artificial


def test_ceiling_equality_zero_loss_and_event_weights():
    x = np.array([[1.0, 0.0, 3.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    j = np.ones((*x.shape, 2))
    loss, grad = fit.metrics(x, j, np.array([1, 3]), np.zeros(1), np.zeros((1, 2)))
    assert loss == pytest.approx([7 / 6, 2, 1 / 3, 0.5, 11 / 6, 0.0])
    bounds = loss.copy()
    bounds[-1] = 1.0
    r, d = fit.excess(loss, grad, bounds)
    assert np.all(r == 0.0) and np.all(d == 0.0)
    for invalid in (bounds[:-1], -bounds):
        with pytest.raises(ValueError):
            fit.excess(loss, grad, invalid)
    with pytest.raises(ValueError):
        fit.metrics(x, j, np.array([3]), np.zeros(1), np.zeros((1, 2)))


@pytest.mark.parametrize("name", fit.LOSSES)
def test_end_to_end_gradient_across_shared_starts_auxiliary_and_gram(name):
    problem, _, point = artificial()
    t = problem.data
    w = features.Waves(Intervals(t))
    v = fit.Reference.measure(t, w, point)
    z = replace(v, mean=1e-5, worst=1e-5, shape=1e-5)
    offer, blocks, _ = gram.proposal(t, point | {"source": "new"})
    field = offers.check_flow(t, offer)
    kernel = integrate.Integrator(field, t.data.mesh, integrate.CHECK, tangent=True)
    coords = gram.Map.make(t, field, offer, blocks)
    obj = fit.Objective(t, field, kernel.run, w, z, name)
    a = coords.x.copy()
    a[-1] += 0.072
    theta, j = coords.image(a)
    r, d = obj.evaluate(theta)
    assert obj.size == len(r) == len(d)
    v = np.random.default_rng(1001).normal(size=len(a))
    left, right = (obj.evaluate(coords.image(a + h * v)[0])[0] for h in [-1e-7, 1e-7])
    np.testing.assert_allclose(d @ j @ v, (right - left) / 2e-7, rtol=3e-5, atol=3e-6)
    assert obj.calls == 3 and obj.points[0].loss == pytest.approx((r @ r) / obj.nyobs)
    f = fit.solve(t, offer, tuple(blocks), w, z, name)
    solver._check(t, offer.seed, f)
    assert f["audits"] and 0 < f["work"]["calls"] <= 108
    assert proof.inspect(t, point | {"result": f["audits"][0]})["verified"]


def test_no_shifted_reference_and_bad_objective():
    problem, _, point = artificial()
    t = problem.data
    w = features.Waves(Intervals(t))
    r = fit.Reference.measure(t, w, point)
    wrong = deepcopy(point)
    wrong["result"]["loss"] += 0.01
    with pytest.raises(ValueError, match="incumbent"):
        fit.Reference.measure(t, w, wrong)
    with pytest.raises(ValueError):
        fit.solve(t, *gram.proposal(t, point | {"source": "new"})[:2], w, r, "bad")
