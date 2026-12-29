"""Independent linear-kernel, group separation and compression checks."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.function_revision import geometry
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def profile():
    rows, m = oscillator()
    d = integrate.Data.prepare(brief(), rows)
    f = integrate.Field.build(brief(), m)
    unit = d.info["scale"]
    gain = 0.2 * unit["drive"] / unit["position"]
    return f, d, np.array([gain, 0.4, -0.5, 0.25, 0.2])


def test_rate_to_output_tangent_includes_latent_memory_and_resets():
    f, d, p = profile()
    tr = geometry.trace(f, d, p)
    assert np.max(abs(tr.panel.residual)) < 1e-6
    assert tr.axis("u1") and tr.axis("z1")
    v = tr.coords["u1"]
    forcing = np.column_stack((v, np.ones(len(v))))
    # u1 already drives y1 with a free gain.
    col = tr.project("y1", forcing)
    assert np.allclose(col[:, 0], tr.panel.refit[:, 0], atol=1e-12)
    # The same input now acts only on the hidden derivative.
    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u", len(f.supplied))
    w = ca.SX.sym("w", f.count)
    rate = f.rhs(x, u, w) + ca.vertcat(0, 1e-5 * u[0])
    aug = replace(f, rhs=ca.Function("added", [x, u, w], [rate]))

    def roll(field):
        return integrate.Integrator(field, d.mesh, integrate.FINE).run(p)[0][0]

    delta = (roll(aug) - roll(f)) * tr.weights[:, 0] / 1e-5
    assert np.allclose(tr.project("z1", forcing)[:, 0], delta, atol=1e-9)
    with pytest.raises(ValueError, match="aligned"):
        tr.project("z1", forcing[:-1])


def test_duplicate_schedules_are_one_group_even_with_changed_ids_and_endpoints():
    rows, _ = oscillator()
    copy = rows[0] | {
        "trajectory_id": "train_108",
        "targets": {"position": [0.0] + [0.9] * 200},
    }
    repeated = [rows[0], rows[1], copy]
    data = integrate.Data.prepare(brief(), repeated)
    assert geometry.designs(data) == [[0, 2], [1]]
    f, _, p = profile()
    with pytest.raises(ValueError, match="three"):
        geometry.trace(f, data, p)
    data = integrate.Data.prepare(brief(), [*repeated, rows[2]])
    t = geometry.trace(f, data, p)
    assert t.panel.sizes == (400, 200, 200)
    assert np.isclose(2 * t.weights[0, 0] ** 2, t.weights[202, 0] ** 2)
    projection = t.project("y1", np.column_stack((t.coords["u1"], t.coords["z1"] ** 2)))
    residual, nuisance, groups, mapping = geometry.compress(t.panel, projection)
    design = np.column_stack((t.panel.residual, t.panel.refit, projection))
    local = np.column_stack((residual, nuisance, mapping))
    for k, sl in enumerate(geometry._slices(t.panel.sizes)):
        a, b = design[sl], local[groups == k]
        assert np.allclose(a.T @ a, b.T @ b, atol=1e-10)
