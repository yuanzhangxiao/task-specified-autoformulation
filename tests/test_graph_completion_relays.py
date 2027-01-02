"""The profiler is a proposal step, including on anonymous synthetic clocks."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.graph_completion import offers, relays, trace
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import models
from tests.test_protected_functions_routes import matched_problem


def test_square_coordinate_map_and_jacobian():
    v = np.array([-0.2, 0.5, 1.0])
    q = offers.Square(0, ("a", "b", "c"), tuple(v.tolist()))
    gain, j = q.image(v)
    x = np.array([1.0, -3.0, 4.0])
    xx = np.outer(x, x)[np.triu_indices(3)]
    assert xx @ gain == pytest.approx((v @ x) ** 2)
    for i, d in enumerate(np.eye(3) * 1e-6):
        a, b = (q.image(z)[0] for z in (v + d, v - d))
        np.testing.assert_allclose((a - b) / 2e-6, j[:, i], atol=1e-8)
    with pytest.raises(ValueError):
        q.image(np.zeros(2))


def test_incomplete_basis_not_screened_until_assembled():
    p, _, item = matched_problem()
    g = models.restore(p.data.brief, item["model"])
    ev = Intervals(p.data)
    d = trace.diagnose(ev, asdict(g))
    assert d.gaps
    supplied, count = relays.menu(p, ev, d, g, "polynomial")
    assert count["profiles"] >= 12
    assert 1 <= len(supplied) <= 3
    for q in supplied:
        f = offers.check_flow(p.data, q)
        assert len(f.model.flows) <= graph.MAX_FLOWS
        assert offers.valid(p, ev, g, f.model) is None
        assert not trace.diagnose(ev, q.seed.model).gaps
        assert f.count == len(q.seed.theta)
    with pytest.raises(ValueError):
        relays.menu(p, ev, d, g, "unknown")
    assert offers.valid(p, ev, g, g) == "still_obstructed"
