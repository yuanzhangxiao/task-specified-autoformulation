"""Cross-task checks of a conservative training-contrast lower bound."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from autoformalism.research import contrast_nmse_screen as audit


def prepare(x, y, extrema, **kw):
    options = {
        "weights": {"pulse": 1, "reference": -1},
        "fitting_event_count": 4,
        "fitting_scale": 1.0,
        "exact_observations": True,
        "affine_cancellation_verified": True,
        "relative_margin_slack": 0,
    }
    return audit.prepare_screen(x, y, extrema, **(options | kw))


def test_conversion_is_attained_with_unequal_lengths_scales_and_inactive_events():
    weights = {"coast": Fraction(3, 2), "shelf": Fraction(-2)}
    sizes = {"coast": 10, "shelf": 13}
    scales = {"coast": Fraction(1, 10), "shelf": Fraction(5, 2)}
    eps = [Fraction(8), Fraction(1, 2), Fraction(0), Fraction(1, 5)]
    count = 5
    energy = sum((w * scales[k]) ** 2 * sizes[k] for k, w in weights.items())
    loss = Fraction(0)
    trajectory = {}
    for k, w in weights.items():
        err = [v * w * scales[k] ** 2 * sizes[k] / energy for v in eps]
        trajectory[k] = err
        loss += sum(v * v for v in err) / (scales[k] ** 2 * sizes[k] * count)
    assert [
        sum(w * trajectory[k][i] for k, w in weights.items()) for i in range(len(eps))
    ] == eps
    cfg = {
        "weights": weights,
        "fitting_scale": scales,
        "witness_sample_counts": sizes,
        "fitting_event_count": count,
    }
    out = audit.nmse_bounds_from_knot_errors(eps, nmse_limit=loss, **cfg)
    assert not out["prune"] and Fraction(out["summed_nmse_lower_bound"]) <= loss
    assert out["summed_nmse_lower_bound"] == pytest.approx(float(loss))
    assert out["single_knot_nmse_lower_bound"] == pytest.approx(
        float(Fraction(64) / (count * energy))
    )
    assert out["strongest_knot"] == 0
    assert audit.nmse_bounds_from_knot_errors(eps, nmse_limit=loss / 2, **cfg)["prune"]
    # A single known uniform-error bound still needs the full scored lengths.
    one = audit.nmse_bounds_from_knot_errors([max(eps)], **cfg)
    assert one["summed_nmse_lower_bound"] == out["single_knot_nmse_lower_bound"]


def test_arbitrary_two_signal_calibration_prunes_sum_only_at_policy_limit():
    x = np.array([[0, 0], [-1, 0], [0, 1], [5, 10], [10, 20], [0, 0]])
    y = [0, -1, 2, 0, 0, 1]
    common = np.column_stack((np.arange(len(y)), np.ones(len(y))))
    per_event = {"pulse": x + common, "reference": common}
    p = prepare(per_event, y, (1, 2), fitting_scale=2.0)
    r = p.evaluate(Fraction(1, 2), nmse_limit=Fraction(7, 2))
    # At the two additional times, the required extrema force errors of
    # >=12.5 and >=25. The zero response in the last row misses 1.
    den = 4 * len(y) * 2 * 2**2
    assert r["status"] == "bounded" and r["prune"]
    assert r["summed_nmse_lower_bound"] == pytest.approx((12.5**2 + 25**2 + 1) / den)
    assert r["single_knot_nmse_lower_bound"] <= 3.5 < r["summed_nmse_lower_bound"]
    assert r["strongest_knot"] == 4 and r["positive_error_knots"] == 3
    assert prepare(x, y, (1, 2), fitting_scale=2.0).evaluate(0.5, nmse_limit=3.5) == r
    assert p.evaluate(0)["summed_nmse_lower_bound"] == 0
    sequence = [
        p.evaluate(float(v))["summed_nmse_lower_bound"]
        for v in np.linspace(0.01, 1, 40)
    ]
    assert sequence == sorted(sequence)
    slack = prepare(
        x, y, (1, 2), fitting_scale=2.0, relative_margin_slack=Fraction(1, 10)
    )
    assert slack.evaluate(0.5)["summed_nmse_lower_bound"] == pytest.approx(
        p.evaluate(0.45)["summed_nmse_lower_bound"]
    )


def test_random_mixing_matches_independent_per_knot_lps_and_never_excludes_feasible():
    rng = np.random.default_rng(702)
    x = rng.normal(size=(45, 2))
    y = rng.uniform(-1.5, 1.5, len(x))
    y[[10, 30]] = [-2, 3]
    Xext = x[[10, 30]]
    p = prepare(
        x, y, (10, 30), weights=[-1, 2, 0.25], fitting_scale=3, fitting_event_count=6
    )
    den = 6 * len(y) * 3**2 * (1 + 4 + 0.25**2)
    for frac in [0.1, 0.37, 0.85, 1.0]:
        # Solve the linear program minimizing one sample's error independently.
        per = []
        for xi, yi in zip(x, y, strict=True):
            constraints = [
                [*Xext[0], 0.0],
                [*(-Xext[1]), 0.0],
                [*xi, -1.0],
                [*(-xi), -1.0],
            ]
            sol = linprog(
                [0, 0, 1],
                A_ub=constraints,
                b_ub=[frac * y[10], -frac * y[30], yi, -yi],
                bounds=[(None, None), (None, None), (0, None)],
                method="highs",
            )
            assert sol.success
            per.append(sol.fun)
        r = p.evaluate(frac)
        assert r["single_knot_nmse_lower_bound"] == pytest.approx(
            max(per) ** 2 / den, abs=1e-13
        )
        assert r["summed_nmse_lower_bound"] == pytest.approx(
            sum(e**2 for e in per) / den, abs=1e-13
        )
        for _ in range(25):
            g = np.linalg.solve(
                Xext,
                [frac * y[10] - rng.uniform(0, 3), frac * y[30] + rng.uniform(0, 3)],
            )
            attained = float(np.sum((x @ g - y) ** 2) / den)
            assert not p.evaluate(frac, nmse_limit=attained)["prune"]


def test_fail_open_on_noise_uncertain_cancellation_bad_grids_and_singular_extrema():
    x = [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]
    y = [0, -1, 2]
    for opt in [
        {"exact_observations": False},
        {"affine_cancellation_verified": False},
        {"weights": [0.0, 0.0]},
        {"witness_sample_counts": [1, 5]},
        {"fitting_event_count": 1},
        {"fitting_scale": 0.0},
        {"fitting_scale": {"other": 1}},
        {"relative_margin_slack": 2.0},
    ]:
        r = prepare(x, y, (1, 2), **opt).evaluate(0.5)
        assert r["status"] == "unresolved" and not r["prune"]
    for bad in [
        np.zeros((3, 2)),
        [[0, 1], [1, 1], [1, np.nextafter(1.0, 2.0)]],
        np.ones((4, 2)),
        [[0, 0], [0, np.inf], [0, 1]],
    ]:
        r = prepare(bad, y, (1, 2)).evaluate(0.5)
        assert r["status"] == "unresolved" and not r["prune"]
    assert not prepare(x, y, (10, 11)).evaluate(1)["prune"]
    assert not prepare(x, y, (1, 2)).evaluate(float("nan"))["prune"]
    assert not audit.nmse_bounds_from_knot_errors(
        [-1],
        weights=[1],
        fitting_event_count=1,
        fitting_scale=1,
        witness_sample_counts=3,
    )["prune"]
