"""Separate forecast and fitting budgets with structurally matched model returns."""

from math import comb, exp, log, sqrt

import numpy as np
import pytest

from autoformalism.search.accuracy_constrained_stopping import (
    _product_upper,
    certify_fit_savings,
)


def compare(losses, fits, **settings):
    count = len(losses["ref"])
    options = {
        "task_ids": [f"task-{i}" for i in range(count)],
        "reference": "ref",
        "margins": (0.01, 0.1),
        "loss_cap": 1.0,
        "fit_cap": 2,
        "delta": 0.05,
        "independent_calibration": True,
    }
    return certify_fit_savings(losses=losses, fits=fits, **(options | settings))


def test_margins_can_select_different_policies_with_one_simultaneous_bound():
    n = 4096
    losses = {
        "ref": np.full(n, 0.1),
        "first": np.full(n, 0.14),
        "careful": np.full(n, 0.101),
    }
    fits = {
        "ref": np.full(n, 2),
        "first": np.ones(n),
        "careful": np.arange(n) % 2 + 1,
    }
    result = compare(losses, fits)
    e = result["comparisons"]["first"]
    # Two challengers, two metrics, three bounds. Constant paired differences
    # give a closed form for the product test, the sharpest bound here.
    alpha = 0.05 / 12

    def constant_upper(value, cap):
        return cap - 0.9 * (cap - value) / (exp(log(1 / alpha) / n) - 0.1)

    assert e["mean_excess_nmse"] == pytest.approx(0.04)
    assert e["upper_excess_nmse"] == pytest.approx(constant_upper(0.04, 1))
    assert e["lower_fits_saved"] == pytest.approx(-constant_upper(-1, 2))
    tight, loose = result["selections"]
    assert tight["selected"] == "careful" and loose["selected"] == "first"
    assert set(loose["eligible"]) == {"careful", "first"}
    single = compare(losses, fits, margins=(0.01,))
    assert single["comparisons"] == result["comparisons"]
    assert single["selections"][0] == tight


def test_accuracy_averages_only_reference_returns_but_cost_uses_all_tasks():
    n = 2048
    ref = np.full(n, np.nan)
    ref[:8] = 0.2
    alt = ref + 0.5
    counts = np.zeros(n)
    counts[:8] = 1
    result = compare(
        {"ref": ref, "alt": alt},
        {"ref": np.full(n, 2), "alt": counts},
        margins=(0.01, 1.0),
    )
    e = result["comparisons"]["alt"]
    assert result["n_returned"] == 8
    assert e["mean_excess_nmse"] == pytest.approx(0.5)
    assert e["mean_fits_saved"] == pytest.approx(2 - 8 / n)
    assert e["lower_fits_saved"] > 1.9
    assert 0.5 < e["upper_excess_nmse"] <= 1
    assert [x["selected"] for x in result["selections"]] == ["ref", "alt"]


def test_fit_lower_bound_uses_paired_counts_including_a_failed_case():
    n = 2048
    loss = np.full(n, 0.5)
    loss[0] = np.nan
    ref = np.arange(n) % 2 + 1
    alt = np.ones(n)
    result = compare({"ref": loss, "alt": loss}, {"ref": ref, "alt": alt})
    term = log(2 * 6 / 0.05)
    sd = 0.5 * sqrt(n / (n - 1))
    radius = min(
        2 * sqrt(2 * log(6 / 0.05) / n),
        sqrt(2 * term / n) * sd + 28 * term / (3 * (n - 1)),
    )
    assert result["comparisons"]["alt"]["lower_fits_saved"] >= 0.5 - radius - 1e-12


def test_ties_are_deterministic_and_evidence_for_both_requirements_is_needed():
    n = 4096
    base = np.zeros(n)
    ones, twos = np.ones(n), np.full(n, 2)
    loss = dict.fromkeys(("ref", "b", "a"), base)
    fits = {"ref": twos, "b": ones, "a": ones}
    chosen = compare(loss, fits, loss_cap=0)
    assert all(row["selected"] == "a" for row in chosen["selections"])
    ties = compare(loss, dict(fits, ref=ones), loss_cap=0)
    assert all(row["selected"] == "ref" for row in ties["selections"])


@pytest.mark.parametrize(
    ("loss", "independent", "status"),
    [
        ([], True, "no_calibration_tasks"),
        ([np.nan], True, "no_returned_models"),
        ([0.1, 0.3], False, "descriptive_only"),
    ],
)
def test_fallback_when_calibration_is_unavailable(loss, independent, status):
    fits = {"ref": np.ones(len(loss)), "alt": np.zeros(len(loss))}
    result = compare(
        {"ref": loss, "alt": loss}, fits, independent_calibration=independent
    )
    assert all(
        s["status"] == status and s["selected"] == "ref" for s in result["selections"]
    )
    assert result["comparisons"]["alt"]["upper_excess_nmse"] is None


@pytest.mark.parametrize(
    ("loss", "fit", "opts", "message"),
    [
        ([0.0, np.nan], [1, 1], {}, "same tasks"),
        ([float("inf"), 0.1], [1, 1], {}, "bounds"),
        ([0.0, 2.0], [1, 1], {}, "bounds"),
        ([0.0, 0.1], [1.5, 0], {}, "integers"),
        ([0.0, 0.1], [1, np.nan], {}, "integers"),
        ([0.0, 0.1], [-1, 2], {}, "integers"),
        ([0.0, 0.1], [1], {}, "one entry"),
        ([[0.0, 0.1]], [1, 1], {}, "one entry"),
        ([0.0, 0.1], [1, 1], {"task_ids": ["a", "a"]}, "unique task"),
        ([0.0, 0.1], [1, 1], {"margins": (0.1, 0.1)}, "margins"),
    ],
)
def test_invalid_inputs_fail_closed(loss, fit, opts, message):
    with pytest.raises(ValueError, match=message):
        compare({"ref": [0.1, 0.1], "alt": loss}, {"ref": [2, 2], "alt": fit}, **opts)


def test_product_inversion_covers_exact_asymmetric_two_point_population():
    # Conditioning on the number of +1 observations gives exact probabilities.
    n, alpha = 24, 0.1
    for p in (0.05, 0.4, 0.8, 1.0):
        misses = 0.0
        for k in range(n + 1):
            values = np.repeat([-1.0, 1.0], [n - k, k])
            upper = _product_upper(values, log(1 / alpha))
            if upper < 2 * p - 1:
                misses += comb(n, k) * p**k * (1 - p) ** (n - k)
        assert misses <= alpha
