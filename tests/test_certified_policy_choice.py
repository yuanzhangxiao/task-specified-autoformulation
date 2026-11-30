"""Finite-sample ODE workflow selection with matched, capped losses and costs."""

from itertools import product
from math import exp, log, sqrt

import pytest

from autoformalism.search.certified_policy_choice import (
    PolicyOutcome,
    TaskOutcomes,
    certify_policy,
)


def sample(count, reference=(0.8, 1.0), challenger=(0.2, 0.2)):
    return [
        TaskOutcomes(
            str(i),
            {
                "fixed": PolicyOutcome(*reference),
                "adaptive": PolicyOutcome(*challenger),
            },
        )
        for i in range(count)
    ]


def choose(tasks, **kwargs):
    settings = {
        "reference": "fixed",
        "challengers": ["adaptive"],
        "loss_cap": 1,
        "cost_cap": 1,
        "price_interval": (0, 1),
        "delta": 0.05,
        "independent_calibration": True,
    }
    return certify_policy(tasks, **(settings | kwargs))


def test_confidence_gate_uses_distinct_endpoints_and_retains_reference_on_a_tie():
    got = choose(sample(100))
    assert got["selected"] == "adaptive" and got["status"] == "certified_improvement"
    lo, hi = got["challengers"]["adaptive"]["endpoints"]
    assert lo["mean_difference"] == pytest.approx(-0.6)
    assert hi["mean_difference"] == pytest.approx(-1.4)
    assert lo["hoeffding_radius"] == pytest.approx(sqrt(2 * log(4 / 0.05) / 100))
    assert lo["empirical_bernstein_radius"] == pytest.approx(14 * log(8 / 0.05) / 297)
    assert lo["radius"] == lo["empirical_bernstein_radius"] < lo["hoeffding_radius"]
    assert hi["radius"] == pytest.approx(2 * lo["radius"])
    point = choose(sample(100), price_interval=(1, 1))
    assert point["comparisons"] == 1
    single = choose(sample(1), price_interval=(0, 0))
    one = single["challengers"]["adaptive"]["endpoints"][0]
    assert single["simultaneous_intervals"] == 1
    assert one["empirical_bernstein_radius"] is None
    assert one["radius"] == pytest.approx(sqrt(2 * log(1 / 0.05)))
    # Identical zero utilities imply an exact zero bound and no improvement.
    same = choose(sample(2, (0, 0), (0, 0)), loss_cap=0, cost_cap=0)
    assert same["selected"] == "fixed"
    assert same["challengers"]["adaptive"]["worst_upper_bound"] == 0


def test_single_good_price_does_not_certify_the_whole_interval():
    # Fewer computations, but poorer terminal quality at zero price.
    got = choose(sample(200, (0.2, 1), (0.4, 0)))
    lo, hi = got["challengers"]["adaptive"]["endpoints"]
    assert hi["upper_bound"] < 0 < lo["upper_bound"]
    assert got["selected"] == "fixed" and got["status"] == "insufficient_evidence"


def test_variance_bound_uses_sample_variance_of_the_paired_differences():
    # Two task classes have opposite costs and distinct losses. Pairing both
    # quantities preserves their covariance in the net utility difference.
    n = 80
    tasks = sample(n, reference=(0.7, 0.5), challenger=(0.2, 0.8))
    for row in tasks[::2]:
        row.outcomes["adaptive"] = PolicyOutcome(0.3, 0.2)
    result = choose(tasks, price_interval=(1, 1))
    bound = result["challengers"]["adaptive"]["endpoints"][0]
    # Differences are -0.2 and -0.7, each with sample frequency 1/2.
    sample_std = 0.25 * sqrt(n / (n - 1))
    term = log(4 / 0.05)
    expected = sample_std * sqrt(2 * term / n) + 28 * term / (3 * (n - 1))
    assert bound["mean_difference"] == pytest.approx(-0.45)
    assert bound["empirical_bernstein_radius"] == pytest.approx(expected)


def test_multiplicity_and_descriptive_non_independent_or_empty_fallback():
    tasks = sample(100)
    for task in tasks:
        task.outcomes["alt"] = PolicyOutcome(0.6, 0.4)
    got = choose(tasks, challengers=["adaptive", "alt"])
    assert got["comparisons"] == 4 and got["selected"] == "adaptive"
    desc = choose(tasks, challengers=["adaptive", "alt"], independent_calibration=False)
    assert desc["selected"] == "fixed" and desc["status"] == "descriptive_only"
    assert desc["challengers"]["adaptive"]["worst_upper_bound"] is None
    assert desc["challengers"]["alt"]["endpoints"][0]["mean_difference"] < 0
    empty = choose([])
    assert empty["selected"] == "fixed" and empty["status"] == "no_calibration_tasks"
    assert empty["challengers"]["adaptive"]["endpoints"][0]["mean_difference"] is None


def test_exact_probability_of_a_false_improvement():
    # Under a fair coin, challenger and reference have identical expected loss.
    # Enumerate the independent calibration law exactly rather than Monte Carlo.
    n = 6
    delta = exp(-1)
    false_improvements = 0
    for values in product([0, 1], repeat=n):
        tasks = [
            TaskOutcomes(
                str(i),
                {"fixed": PolicyOutcome(x, 0), "adaptive": PolicyOutcome(1 - x, 0)},
            )
            for i, x in enumerate(values)
        ]
        got = choose(tasks, cost_cap=0, price_interval=(0, 0), delta=delta)
        false_improvements += got["selected"] != "fixed"
    assert 0 < false_improvements / 2**n <= delta


def test_rejects_duplicate_or_incomplete_units_and_outcomes_outside_known_caps():
    row = sample(1)[0]
    with pytest.raises(ValueError, match="unique task"):
        choose([row, row])
    with pytest.raises(ValueError, match="pairing"):
        choose([TaskOutcomes("one", {"fixed": PolicyOutcome(0.5, 0)})])
    with pytest.raises(ValueError, match="bounds"):
        choose(sample(2, challenger=(0, 1.1)))
    with pytest.raises(ValueError, match="bounds"):
        choose(sample(1, challenger=(float("nan"), 0)))
    with pytest.raises(ValueError, match="bounds"):
        choose(sample(1), price_interval=(1, 0))
    with pytest.raises(ValueError, match="distinct"):
        choose(sample(1), challengers=["adaptive", "adaptive"])
