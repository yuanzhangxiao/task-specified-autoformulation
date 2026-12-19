"""Check skipped queries and probability error against all remaining outcomes."""

import numpy as np
import pytest

from scripts.fit_mass import scan, verify


def test_can_omit_unseen_outcome_including_changed_label():
    costs = np.array([-2.0, -13.0])
    prior = np.log([0.4, 0.6])
    called = []

    def ask(j):
        called.append(j)
        return -1.0

    r = scan(costs, np.array([0.0, -11.0]), prior, ask, 0.01)
    assert called == [0] and r["skipped"] == [1]
    assert np.exp(r["log_z"]) == pytest.approx(
        0.2 * (np.exp(-2) + np.exp(-1)) + 0.3 * np.exp(-13)
    )
    assert np.exp(r["log_r"]) == pytest.approx(0.3 * np.exp(-11))
    full = np.array([-2.0, -1.0, -13.0, -11.0])
    x = verify(r, prior, full, np.array([[True], [True], [True], [False]]))
    assert x["actual_mass"] == pytest.approx(x["bound"])
    assert x["largest_error"] == pytest.approx(x["bound"])


def test_no_skip_invalid_input_and_bad_certificate():
    s = np.array([-10000.0, -10001.0])
    r = scan(s, s, s, s.__getitem__, 0.0)
    assert r["skipped"] == [] and r["log_r"] is None and r["bound"] == 0
    with pytest.raises(ValueError, match="Refit"):
        scan(s, s, s, lambda _: 0.0, 0.01)
    with pytest.raises(ValueError):
        scan(s, s - 1, s, s.__getitem__, 0.1)
    with pytest.raises(ValueError):
        verify(r, s, s, np.zeros((4, 1), bool))


def test_random_mask_respects_any_statement():
    rng = np.random.default_rng(357)
    for n in [2, 5, 20]:
        upper = -rng.exponential(5, size=n)
        scores = np.repeat(upper, 2) - rng.exponential(size=2 * n)
        prior = rng.normal(size=n)
        labels = rng.random((2 * n, 4)) > 0.5
        for eps in [0.01, 0.3, 0.9]:
            r = scan(scores[::2], upper, prior, scores[1::2].__getitem__, eps)
            z = verify(r, prior, scores, labels)
            assert z["bound"] <= eps


def test_assessment_never_requests_skipped_scores_or_labels():
    from scripts.fit_mass import assess

    def recover(index):
        assert index == 0
        return -1.0, np.array([False, True])

    start = np.array([-2.0, -18.0])
    caps = np.array([0.0, -15.0])
    prior = np.log([0.4, 0.6])
    initial = np.array([[True, True], [False, True]])
    r = assess(start, caps, prior, initial, recover, 0.01)
    assert r["skipped"] == [1]
    assert r["p_evaluated"][2] == pytest.approx(1)
    assert 0 < r["p_evaluated"][0] < 0.5
    # The query did not know the label of the last recovery attempt.
    for label in [True, False]:
        full = np.array([initial[0], recover(0)[1], initial[1], [label, label]])
        scores = np.array([-2, -1, -18, -15])
        check = verify(r, prior, scores, full)
        assert all(np.array(r["lower"]) <= np.array(check["p_full"]) + 1e-12)
        with pytest.raises(ValueError, match="outside"):
            verify(dict(r, lower=[1.0] * 3), prior, scores, full)
    with pytest.raises(ValueError, match="recovered claims"):
        assess(start, caps, prior, initial, lambda j: (0, [False]), 0.01)
