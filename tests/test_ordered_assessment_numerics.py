"""Extreme coordinates, proof constants and parity of an independent replay."""

import numpy as np
import pytest
from scipy.stats import norm

from scripts.ordered_assessment import (
    assessment,
    audit,
    metrics,
    numerics,
    predictive,
    simulate,
    storage,
)


def test_expansion_avoids_difference_of_constants():
    r = predictive.Ratio.build(np.array([[1e-9]]))
    x = np.arange(4.0)[:, None]
    assert numerics.Expanded(r).scores(np.array([1e9]), x) == pytest.approx(
        x[:, 0] - 0.5
    )


def test_analytic_bound_and_replay():
    cfg = storage.settings()
    src = simulate.Source.build("matched")
    m = assessment.Review.prepare(src.d, "broad", cfg, 200)
    null = src.matrices[0][128:, 0]
    assert numerics.ceiling(m.test, null) == pytest.approx([0.025, 0.025])
    a, b = numerics.ceiling(m.test, src.matrices[1][128:, -4])
    # Eight active observations in two blocks, four functions in the input prior.
    shift = np.sqrt(8 * 2 * 4 * np.var([-1, -0.3, 0.4, 0.9]) / 4)
    assert a == pytest.approx(norm.cdf(norm.ppf(0.025) + shift))
    assert b == pytest.approx(0.025)
    report = numerics.synthetic(simulate.block(src, cfg, 2, 0, 1))
    assert report["comparisons"] == 6 and report["changed"] == 0


def test_independent_crosscheck_rejects_different_inclusion():
    table = {"primary": metrics.actions(np.array([1]), np.array([2]))}
    with pytest.raises(ValueError, match="retention"):
        audit.verify_table(table, {"packets": 1, "inclusion": {"count": 1}})
    assert audit.receipts()["protocol"] == "ordered-summary-1"
