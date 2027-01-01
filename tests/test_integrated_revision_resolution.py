"""A stable forced filter can be underresolved without being a bad equation."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.information_revision import resolution
from scripts.robust_transfer.surgery import Seed
from tests.test_robust_transfer_models import observed, one


def fixture():
    problem = one()
    raw = observed()
    raw["flows"][0]["shape"] = "sin"
    return problem, Seed(raw, [0.1, 0.26, 0.05], None)


def test_nested_mesh_resolves_at_same_point_and_matches_closed_form():
    p, s = fixture()
    t = p.data
    first = resolution.at(t, s, 1)
    assert first["issues"] == ["mesh discrepancy"]
    trace = resolution.refine(t, s, first)
    assert len(trace) == 3 and not trace[-1]["issues"]
    assert all(step["theta"] == s.theta for step in trace)
    assert resolution.review(p, s, trace[-1])["grade"] == "supported"
    values = resolution.values(t, s, 4)
    assert t.loss(values)["loss"] == pytest.approx(trace[-1]["loss"])
    # Drive rises linearly at a known physical slope in common model units.
    a, b, w = s.theta
    info = t.data.info
    h = info["duration"] / (w * info["scale"]["drive"])
    time = np.array(t.rows[0]["time"][1:]) / info["duration"]
    true = (
        a
        * (b * np.sin(h * time) - h * np.cos(h * time) + h * np.exp(-b * time))
        / (b * b + h * h)
    )
    np.testing.assert_allclose(values[0, : len(time)], true, atol=5e-6)
    with pytest.raises(ValueError, match="Changed"):
        resolution.refine(t, replace(s, theta=[0.1, 0.25, 0.05]), first)
    with pytest.raises(ValueError, match="Changed"):
        resolution.review(p, s, trace[-1] | {"loss": 0.0})


def test_domain_errors_and_contract_errors_cannot_be_rescued():
    p, s = fixture()
    first = {"theta": s.theta, "issues": ["domain y1"]}
    assert resolution.refine(p.data, s, first) == [first]
    q = integrate.inputs(p.data.rows[0])
    with pytest.raises(ValueError, match="starts"):
        resolution.schedule(q | {"targets": {}}, 2)
    with pytest.raises(ValueError, match="mesh"):
        resolution.schedule(q, 8)
    with pytest.raises(ValueError, match="bounded"):
        resolution.at(p.data, replace(s, theta=[0.1, 0.8, 0.05]), 4)
    with pytest.raises(ValueError, match="clean"):
        resolution.subdivide(replace(p.data, noisy=True), 2)
    with pytest.raises(ValueError, match="certificate"):
        resolution.review(
            replace(p, context=replace(p.context, limits=(1,))), s, {"factor": 2}
        )
