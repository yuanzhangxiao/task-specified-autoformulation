"""Calibration simulations are disjoint and use actual fitted density receipts."""

import numpy as np
import pytest

from scripts.graph_release import projection_study as s


def test_closure_against_slow_all_supersets():
    mask = np.random.default_rng(1).normal(size=(32, 60)) > -0.5
    closed = s._closed(mask)
    for i, x in enumerate(closed):
        np.testing.assert_array_equal(
            x, mask[[j for j in range(32) if j & i == i]].all(axis=0)
        )
    with pytest.raises(ValueError):
        s._closed(mask[:9])


def test_matched_discrepancy_keeps_fitting_and_differences_exact():
    a, b = s.generate(s.CASES["moderate"], 2)
    c, d = s.generate(s.CASES["shared_discrepancy"], 2)
    assert a == c and b != d and s.assessment.split(a + b) == (a, b)
    diff = np.array(
        [
            np.subtract(r["targets"]["y"], t["targets"]["y"])
            for r, t in zip(b, d, strict=True)
        ]
    )
    np.testing.assert_allclose(diff, diff[:1].repeat(len(b), axis=0), atol=1e-13)


def test_study_and_first_replay_agree(tmp_path):
    q = s._run(tmp_path, s.CASES["strong"], 1, 20)
    assert q["issued"] >= 2
    assert (
        q["stats"]["conditioned"]["challenge_u"] >= q["stats"]["profile"]["challenge_u"]
    )
    assert s._aggregate([q])["conditioned"]["challenge_u"]["across_fit_se"] is None
