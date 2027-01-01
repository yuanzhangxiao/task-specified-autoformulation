"""Absolute drift, overlap and finite differences in a response objective."""

import numpy as np
import pytest

from scripts.independent_verifier.training import Training
from scripts.information_revision.evidence import Evidence
from scripts.information_revision.waveforms import Responses
from tests.test_protected_functions_routes import matched_problem


def test_full_contrast_and_absolute_level_disagree_and_jacobian_is_linear():
    t = matched_problem()[0].data
    ev = Evidence(t)
    design = Responses(ev, ev.pairs)
    y = t.data.reference
    shifted = design.summary(y + 0.1)
    assert shifted["abs_nmse"] == pytest.approx((0.1 * t.data.mesh.weight[0]) ** 2)
    assert shifted["energy_recovered"] == 1
    blank = design.summary(y * 0)
    assert abs(blank["energy_recovered"]) < 1e-12 and not blank["visible"]
    assert all(p["time_error"] is None for p in blank["pairs"])
    jac = np.random.default_rng(34).normal(size=(*y.shape, 3))
    projected = design.apply(jac)
    eps = 1e-6
    for i in range(3):
        d = (design.apply(y + eps * jac[:, :, i]) - design.apply(y)) / eps
        np.testing.assert_allclose(projected[:, i], d, atol=1e-9)
    assert len(design.grouped(projected)) == len(set(design.keys))
    with pytest.raises(ValueError):
        design.apply(y[:, 1:])
    with pytest.raises(ValueError):
        Responses(ev, [])


def test_a_duplicate_input_pair_is_not_an_extra_vote():
    t = matched_problem()[0].data
    scores = []
    rows = [*t.rows, t.rows[0] | {"trajectory_id": "train_dummy"}]
    for sample in (t, Training.prepare(t.brief, rows)):
        ev = Evidence(sample)
        p = Responses(ev, ev.pairs)
        x = sample.data.reference * sample.data.mesh.unit[:, None]
        scores.append(float(np.linalg.norm(p.apply(x))))
    assert scores[0] == pytest.approx(scores[1], abs=1e-14)
