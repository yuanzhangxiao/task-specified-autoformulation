"""Check the training-only continuation kernel independently of final scoring."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths.integrate import Integrator
from scripts.joint_fitting.objective import Objective, window_mask, windows
from tests.test_feedback_paths_integrate import fixture


def test_window_boundary_resets_target_only_and_carries_hidden_derivatives():
    field, d, p = fixture()
    s = Integrator(field, d.mesh, 2, tangent=True)
    with pytest.raises(ValueError, match="sensitivities"):
        windows(Integrator(field, d.mesh, 2), d)
    run = windows(s, d)
    values, slopes = run(p)
    original, _ = s.run(p)
    starts = window_mask(d.mesh.batch.sizes)
    assert np.flatnonzero(starts).tolist() == list(range(0, 60, 6))
    # New events start afresh. At interior boundaries a manual single step
    # with refreshed measured value and retained hidden values must agree.
    for k in [0, 30]:
        np.testing.assert_allclose(values[:, k : k + 6], original[:, k : k + 6])
    for k in [6, 18, 36]:
        x = np.zeros_like(s.start)
        x[0], x[1 : s.nx] = d.prior[0, k], values[1:, k - 1]
        nxt = np.asarray(s.step(x, *(a[:, k] for a in s.args), p))
        np.testing.assert_allclose(values[:, k], nxt[: s.nx, 0])
    for h in np.eye(field.count):
        fd = (run(p + h * 1e-6)[0] - run(p - h * 1e-6)[0]) / 2e-6
        np.testing.assert_allclose(slopes @ h, fd, atol=1e-6, rtol=1e-5)


def test_continuous_domain_penalties_and_initial_derivatives():
    f, d, p = fixture()
    d = replace(d, mesh=replace(d.mesh, domains=("positive",)))
    s = Integrator(f, d.mesh, 2, tangent=True)

    def shifted(theta):
        x, j = s.run(theta)
        return x - 10.0, j

    obj = Objective(f, d, shifted, 1 + 2 * f.count)
    r, j = obj.evaluate(p)
    assert len(r) == 3 * d.reference.size and not obj.history[0].feasible
    for h in np.eye(f.count):
        fd = (obj.evaluate(p + h * 1e-6)[0] - obj.evaluate(p - h * 1e-6)[0]) / 2e-6
        np.testing.assert_allclose(j @ h, fd, atol=3e-6, rtol=1e-5)


def test_rejected_probes_are_counted_and_duplicate_calls_cached():
    f, d, p = fixture()

    def bad(_):
        return np.full((3, 60), np.nan), np.zeros((3, 60, len(p)))

    obj = Objective(f, d, bad, 3)
    obj.solve(p, np.zeros_like(p), 10 * np.ones_like(p))
    assert obj.calls == obj.failed == 3 and not obj.history
    assert obj.status == "unstable_start"
    assert obj.evaluate(obj.cache[0]) is obj.cache[1]
    with pytest.raises(RuntimeError, match="budget"):
        obj.evaluate(p * 2)
    with pytest.raises(ValueError, match="budget"):
        Objective(f, d, bad, 0)
