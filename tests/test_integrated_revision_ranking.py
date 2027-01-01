"""Independent controls for ranked input and latent rate corrections."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.function_revision import geometry
from scripts.information_revision import edits, ports, ranking, resolution
from scripts.information_revision.evidence import Evidence
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed
from tests.test_integrated_revision_evidence import TARGETS, A, B, pair
from tests.test_integrated_revision_invariance import relabel
from tests.test_protected_functions_routes import matched_problem


def test_ranking_propagates_and_preserves_common_start_and_relabels():
    p, _, parent = matched_problem()
    seed = Seed.parent(parent)
    result = ranking.choose(p, Evidence(p.data), parent)
    assert result["selected"] == [Seed(**s).identity() for s in result["seeds"]]
    assert len(result["seeds"]) == 3
    assert result["ranked"][0]["gain"] > 0.85
    assert result["ranked"][0]["port"]["receiver"] == "y1"
    for s in result["seeds"]:
        child = Seed(**s)
        assert child.link["source"] == "u2"
        assert not child.link["replaced"]
        assert not any(child.theta[i] for i in child.link["indices"])
        np.testing.assert_allclose(
            resolution.values(p.data, child),
            resolution.values(p.data, seed),
            atol=1e-13,
        )
    other = relabel(p)
    b = ranking.choose(other, Evidence(other.data), parent)
    assert b["selected"] == result["selected"]
    np.testing.assert_allclose(
        [x["gain"] for x in b["ranked"]],
        [x["gain"] for x in result["ranked"]],
        atol=1e-9,
    )
    assert not ranking.choose(p, Evidence(p.data), None)["seeds"]
    with pytest.raises(ValueError):
        ranking.choose(p, Evidence(p.data), parent, 4)


def test_linear_sensitivity_matches_direct_refit_tangent_and_no_alias_activation():
    p, _, parent = matched_problem()
    seed = Seed.parent(parent)
    t = p.data
    f = models.build(t.brief, seed.model, None)
    tr = geometry.trace(f, t.data, np.array(seed.theta))
    port = ports.Port("u2", "u2", "y1", "y1")
    v = next(edits.generate(port, f.model, tr.coords, edits.rates(t.data)))
    x = tr.project(
        "y1", ranking.design(v, tr.coords, t.data.mesh.batch.delta, tr.reset)
    )
    dx = ranking.unstack(tr, t.data.mesh, x)
    child = edits.transport(t, seed, v, ())

    def value(h):
        q = replace(child, theta=[*child.theta[:-1], h])
        return resolution.values(t, q) * t.data.mesh.weight[:, None]

    np.testing.assert_allclose(
        dx[:, :, 0], (value(1e-5) - value(-1e-5)) / 2e-5, atol=1e-8
    )
    with pytest.raises(ValueError):
        edits.graph_for(f.model, v, (len(f.model.flows),))


def test_later_contrast_protection_does_not_duplicate_earlier_response():
    ev = Intervals(pair(A, B, TARGETS))
    old = {("u2", "y1")}
    assert len(ev.pairs) == 1 and len(ev.segments) == 2
    assert ev.missing(old) == ev.missing(set())
    assert ev.lost(old, set()) == [("y1", 0, 1, 3)]
    assert ev.lost(old, {("u1", "y1")}) == []


def test_analytic_filter_reset_and_constant_response():
    q = edits.filter_axis(
        np.array([1.0, 1.0, -1.0, 1.0, 1.0, -1.0]),
        np.array([0.25, 0.75, 1.0]),
        [True, False, True],
        1.0,
        0.0,
    )
    np.testing.assert_allclose(
        q,
        [
            0.0,
            1 - np.exp(-0.25),
            0.0,
            1 - np.exp(-0.25),
            1 - np.exp(-1),
            np.exp(-1) - 1,
        ],
    )
