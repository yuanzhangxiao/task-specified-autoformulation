from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.guarded_completion import gram
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import fit
from scripts.robust_transfer import solver
from scripts.robust_transfer.surgery import Seed
from scripts.separate_protection import search
from tests.test_graph_completion_numeric import artificial


def fixture():
    p, _, prior = artificial()
    t = p.data
    start, blocks, _ = gram.proposal(t, prior | {"source": "synthetic"})
    mapping = gram.Map.make(t, search.coordinates(t, prior)[0], start, blocks)
    params = mapping.image(mapping.x)[0].tolist()
    point = prior | {"result": prior["result"] | {"theta": params}}
    offer = replace(start, seed=replace(start.seed, theta=params))
    anchor = search.Anchor.build(Intervals(t), fit.values(t, prior))
    ref = fit.Reference.measure(t, anchor.marks.w, prior)
    return t, point, anchor, ref, (offer, blocks)


def test_tangent_from_measured_error_to_parameters():
    t, pt, anchor, ref, inherited = fixture()
    f, coord, delta = search.coordinates(t, pt, inherited)
    assert delta < 1e-11
    raw, native, err = search.coordinates(t, pt)
    assert err == 0 and raw.count == f.count
    np.testing.assert_allclose(native.x, coord.image(coord.x)[0])
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    obj = search.Guided(anchor, f, kernel.run, ref)
    x = coord.x + np.random.default_rng(2148).normal(0, 0.03, len(coord.x))
    r, j = obj.evaluate(coord.image(x)[0])
    assert len(j) == obj.size == len(r)
    assert obj.points[0].loss == pytest.approx(float(r @ r / obj.nyobs))
    vec = np.random.default_rng(100).normal(size=len(x))
    a, b = [obj.evaluate(coord.image(x + eps * vec)[0])[0] for eps in (-1e-7, 1e-7)]
    np.testing.assert_allclose(
        j @ coord.image(x)[1] @ vec, (b - a) / 2e-7, atol=4e-6, rtol=2e-5
    )


def test_three_numerical_searches_and_failed_seed():
    t, pt, anchor, ref, inherited = fixture()
    f, coord, _ = search.coordinates(t, pt, inherited)
    stored = coord.x.copy()
    for name in search.SEARCHES:
        obj = search.solve(anchor, f, coord, ref, name)
        solver._check(t, Seed.parent(pt), obj)
        assert obj["objective"] == name
        assert 1 <= obj["work"]["calls"] <= 108
        assert 1 <= len(obj["audits"]) <= 2
        assert obj["best_stable"] <= obj["first_stable"]
        np.testing.assert_array_equal(stored, coord.x)
    with pytest.raises(ValueError, match="Unknown"):
        search.solve(anchor, f, coord, ref, "prior")
    wrong = pt | {"result": pt["result"] | {"theta": (coord.x + 0.1).tolist()}}
    with pytest.raises(ValueError, match="starting"):
        search.coordinates(t, wrong, inherited)
