"""A sufficient condition to avoid computing any deletion projections."""

import numpy as np

from scripts.graph_release import minimax, span, span_gate


def test_borderline_uses_exact_not_rounded_difference():
    d = minimax.Matrix(np.ones((2, 1)), np.ones(2), np.array([-(2.0**-70), 0]), 1.0)
    assert not span_gate.unnecessary(d)
    assert span_gate.unnecessary(
        minimax.Matrix(d.columns, d.measured, np.zeros(2), 1.0)
    )
    assert span_gate.unnecessary(
        minimax.Matrix(d.columns, np.array([1.1, 0.0]), np.zeros(2), 1.0)
    )


def test_no_requirement_in_skipped_cases():
    rng = np.random.default_rng(564)
    for i in range(80):
        a = rng.integers(-30, 31, (8, 4)).astype(float)
        x, y = rng.normal(size=(2, 8))
        d = minimax.Matrix(a, x, y, i / 20)
        expected = (
            sum(d.delta(j) ** 2 for j in range(8)) <= 8 * minimax.number(d.limit) ** 2
        )
        assert span_gate.unnecessary(d) == expected
        if expected:
            assert not span.project(d).required


def test_timing_check_preserves_exact_receipts():
    assert span_gate._compare("dense", 30, False)["skipped"]
