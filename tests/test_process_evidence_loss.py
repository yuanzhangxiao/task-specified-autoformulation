"""Match full training and intervention losses to direct arithmetic."""

import numpy as np
import pytest

from scripts.feedback_paths.integrate import Data, Integrator
from scripts.process_evidence.loss import Fit, projections
from tests.test_controlled_recovery import rows
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_integrate import fixture


def test_matched_design_value_and_tangent_are_exact():
    b = brief()
    samples = [
        r | {"trajectory_id": f"train_{i}", "covariates": {}}
        for i, r in enumerate(rows())
    ]
    data = Data.prepare(b, samples)
    spec = {"kind": "adaptation", "source": "u1", "target": "y1"}
    pairs = projections(b, samples, [spec, spec])
    assert len(pairs) == 1
    jac = np.arange(data.reference.size * 2, dtype=float).reshape(1, -1, 2) / 100

    def call(p):
        return data.reference + jac @ p, jac

    fit = Fit(data, None, call, pairs, 8)
    p = np.array([0.1, 0.4])
    r, d = fit.evaluate(p)
    assert r.shape == (fit.size,)
    assert fit.evaluate(p)[0] is r and fit.calls == 1
    r0 = (jac @ p) * data.mesh.weight[:, None]
    actual = fit.design.apply(r0)
    a, c = np.column_stack([np.zeros(2), r0.reshape(2, -1)])
    pair = pairs[0]
    j = pair["start"]
    e = pair["end"]
    p1, p2 = pair["absolute"]["peak"], pair["controlled"]["peak"]
    truth = (
        np.array(
            [
                a[p1] - a[j],
                a[e] - a[j],
                a[p2] - a[j] - c[p2] + c[j],
                a[e] - a[j] - c[e] + c[j],
            ]
        )
        / 2
    )
    np.testing.assert_allclose(actual, truth, atol=1e-14)
    assert fit.points[0].loss == pytest.approx(np.mean(r0**2) + truth @ truth)
    for unit in np.eye(2):
        diff = (
            fit.evaluate(p + unit * 1e-6)[0] - fit.evaluate(p - unit * 1e-6)[0]
        ) / 2e-6
        np.testing.assert_allclose(d @ unit, diff, atol=1.0e-7)


def test_charges_bad_calls_and_uses_complete_rollouts():
    f, d, p = fixture()
    s = Integrator(f, d.mesh, 2, tangent=True)
    obj = Fit(d, f, s.run, [], 4)
    obj.solve(p, p * 0, p + 1.0)
    assert 1 <= obj.calls <= 4
    assert obj.points
    with pytest.raises(ValueError):
        Fit(d, None, s.run, [], 109)
    bad = Fit(d, None, lambda a: (np.array([[np.nan]]), np.zeros((1, 1, 1))), [], 3)
    bad.solve(p, p * 0, p + 1.0)
    assert bad.bad == 3
    with pytest.raises(RuntimeError):
        bad.evaluate(p + 5.0)
