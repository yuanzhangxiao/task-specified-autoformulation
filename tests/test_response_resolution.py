"""Check the multiresolution evidence against direct likelihood calculations."""

from itertools import permutations

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from scripts import response_resolution as rr

LAWS = (
    rr.dc.Law("exp", 0.2, 0.4),
    rr.dc.Law("matern32", 0.1, 0.2),
    rr.dc.Law("exp", 0.2, 0.1),
)
LABELS = np.array([[True, False, True], [False, True, True], [True, True, True]])
PRIOR = np.log([0.1, 0.3, 0.6])


def _example():
    times = [np.arange(17.0), np.linspace(0.0, 2.0, 21), np.linspace(0.0, 4.0, 15) ** 2]
    rng = np.random.default_rng(0)
    errors = [rng.normal(scale=0.1, size=(len(t) - 1, 2, 3)) for t in times]
    return times, errors, rr.likelihoods(times, errors, LAWS)


def test_nested_averages_ignore_initial_value_and_keep_duration_weights():
    t = np.array([0.5, 0.51, 0.54, 0.6, 0.9, 1.0, 1.5])
    level = rr.window_matrix(t, 1)
    np.testing.assert_allclose(level[0], np.diff(t))
    for bins in rr.BINS:
        a = rr.window_matrix(t, bins)
        assert np.all((a > 0).sum(axis=0) == 1)
        np.testing.assert_allclose(a, rr.window_matrix(t * 60, bins), atol=1e-12)
        b = rr.window_matrix(t, bins * 2)
        np.testing.assert_allclose(a @ np.linalg.pinv(b) @ b, a, atol=1e-12)


def test_marginals_on_unequal_grids_reproduce_direct_joint_gaussians():
    times, errors, blocks = _example()
    residual = np.concatenate(errors, axis=0)[:, 1, 2]
    for idx, law in enumerate(LAWS):
        cov = block_diag(*(rr.dc.covariance(t, law, 0.0) for t in times))
        for name, n in (("level", 1), ("means", 1), ("8", 8), ("full", None)):
            a = (
                block_diag(*(rr.window_matrix(t, n) for t in times))
                if n
                else np.eye(len(cov))
            )
            if name == "level":
                a = a.mean(axis=0, keepdims=True)
            expected = multivariate_normal.logpdf(a @ residual, cov=a @ cov @ a.T)
            assert blocks[name][:, 1, 2, idx].sum() == pytest.approx(expected, rel=1e-8)
    for j, t in enumerate(times):
        np.testing.assert_allclose(
            blocks["full"][j],
            rr.dc.log_laws(t, errors[j], noise_sd=0.0, laws=LAWS),
            rtol=1e-10,
        )


@pytest.mark.parametrize("axis", [0, 1])
def test_conditional_and_group_increments_are_additive_and_order_averaged(axis):
    _, _, blocks = _example()
    path = rr.summarize(blocks, PRIOR, LABELS)
    assert path["full"]["log_odds"][2] is None
    total = sum(path[s]["increment"][0] for s in rr.STAGES)
    assert total == pytest.approx(
        path["full"]["log_odds"][0] - path["prior"]["log_odds"][0]
    )
    allocation = rr.attribute(blocks, PRIOR, LABELS, axis=axis)
    n = blocks["8"].shape[axis]
    averages = [[] for _ in range(n)]
    for order in permutations(range(n)):
        partial = blocks["8"].copy()
        start = path["8"]["log_odds"][0]
        for j in order:
            np.swapaxes(partial, 0, axis)[j] = np.swapaxes(blocks["full"], 0, axis)[j]
            end = rr.dc._odds(PRIOR, partial, LABELS)[0]
            averages[j].append(end - start)
            start = end
    np.testing.assert_allclose([r[0] for r in allocation], np.mean(averages, axis=1))
    assert all(r[2] is None for r in allocation)


def test_same_common_error_distinct_response_and_no_double_counting():
    # Two interventions have equal and opposite residuals under the rival.
    t = np.arange(5.0)
    x = np.zeros((4, 1, 2))
    x[:, 0, 1] = 2
    labels = np.eye(2, dtype=bool)
    blocks = rr.likelihoods([t, t], [x, -x], LAWS)
    path = rr.summarize(blocks, np.log([0.5, 0.5]), labels)
    assert path["level"]["probability"] == pytest.approx([0.5, 0.5])
    assert path["means"]["probability"][0] > 0.999
    assert path["full"]["increment"] == pytest.approx([0.0, 0.0])


def test_nested_choice_and_predictive_weights_never_see_the_scored_event():
    times, errors, blocks = _example()
    rows = [
        {"time": t, "targets": {"z": np.zeros(len(t)), "q": np.zeros(len(t))}}
        for t in times
    ]
    pred = {
        "targets": ["z", "q"],
        "scales": {"z": 1.0, "q": 1.0},
        "predictions": [
            [np.vstack((np.zeros(2), x[:, :, k])) for x in errors] for k in range(3)
        ],
    }
    before = rr.inner_choice(blocks, PRIOR, errors, times, 0)
    check = rr.leave_out(blocks, PRIOR, rows, pred)
    errors[0] += 100.0
    other = rr.likelihoods(times, errors, LAWS)
    assert before == rr.inner_choice(other, PRIOR, errors, times, 0)
    rows[0]["targets"]["z"][1:] -= 100.0
    rows[0]["targets"]["q"][1:] -= 100.0
    second = rr.leave_out(other, PRIOR, rows, pred)
    for k in rr.CHOICES:
        assert check[k][0]["highest_weight"] == second[k][0]["highest_weight"]
        assert check[k][0]["rmse"] < second[k][0]["rmse"]
        assert check[k][0]["window_log_score"] > second[k][0]["window_log_score"]
    assert rr.inner_choice(blocks, PRIOR, errors[:2], times[:2], 0)["stage"] is None


def test_early_and_late_errors_have_separate_scores():
    t = np.arange(5.0)
    target = np.array([[10.0, 9.0], [7.0, 9.0], [9.0, 9.0], [10.0, 9.0], [10.0, 9.0]])
    forecast = target.copy()
    forecast[:, 0] = [10, 10, 8, 9, 9]
    row = rr._performance(t, target, forecast, np.array([2.0, 1.0]))
    assert row["peak_time"] == 0.25
    assert row["peak_magnitude"] == 0.25
    assert row["terminal"] == 0.25
    assert (
        rr._performance(t, target, target * 0 + target[0], np.ones(2))["missing_peak"]
        == 1
    )


def test_malformed_inputs_fail_closed():
    for t, n in (([0.0, 0.0], 1), ([1.0, 0.0], 2), ([0.0, 1.0], 0), ([0.0, np.inf], 2)):
        with pytest.raises(ValueError):
            rr.window_matrix(np.array(t), n)
    with pytest.raises(ValueError):
        rr.likelihoods([np.arange(4.0)], [np.ones((4, 2, 2))], LAWS)
    with pytest.raises(ValueError):
        rr.likelihoods(
            [np.arange(4.0)], [np.ones((3, 2, 2))], (rr.dc.Law("exp", 1, 0),)
        )
    with pytest.raises(ValueError):
        rr.summarize({}, np.zeros(3), LABELS)
    with pytest.raises(ValueError):
        rr.attribute({}, PRIOR, LABELS, axis=2)


def test_guard_checks_both_resolutions_and_priors_and_requires_a_rival():
    def stage(p):
        return {"probability": [p, 1.0], "log_odds": [np.log(p / (1 - p)), None]}

    one = {"one": {"path": {"8": stage(0.96), "full": stage(0.98)}}}
    assert rr.sensitivity(one, 0) == "support"
    assert rr.sensitivity(one, 1) == "no rival"
    one["two"] = {"path": {"8": stage(0.91), "full": stage(0.99)}}
    assert rr.sensitivity(one, 0) == "unresolved"
    one["two"]["path"]["full"] = stage(0.01)
    assert rr.sensitivity(one, 0) == "reversal"
    with pytest.raises(ValueError):
        rr.sensitivity(one, 0, threshold=0.1)


def test_boundary_roundoff_cannot_put_coarse_and_fine_bins_in_conflict():
    t = np.array([0.0, 0.1, 0.5 + 0.2e-11, 0.5 + 0.3e-11, 0.75, 1.0])
    a, b = [rr.window_matrix(t, n) for n in (2, 4)]
    np.testing.assert_allclose(a @ np.linalg.pinv(b) @ b, a, atol=1e-12)
