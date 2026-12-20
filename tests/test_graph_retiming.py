"""Check against analytic isotonic regression and a small exhaustive search."""

from itertools import combinations_with_replacement

import numpy as np
import pytest

from scripts.graph_retiming.bounds import bracket


def series(x, y, output=None):
    return (
        np.arange(len(x)),
        {"a": x},
        {"a": y},
        {"a": 1.0 if output is None else output},
    )


def test_bound_includes_attained_joint_optimum_on_one_segment():
    q = series([0, 2.9, 0.1, 9], [0, 3, 6, 9])
    truth = 2 * 1.4**2 / 3
    prev = (0, 100)
    for depth in range(6):
        result = bracket(*q, width=3, depth=depth)
        assert result.lower <= truth + 1e-10
        assert result.upper >= truth - 1e-10
        assert result.lower >= prev[0] - 1e-10 and result.upper <= prev[1] + 1e-10
        assert np.sqrt(result.upper) - np.sqrt(result.lower) <= 3 / (2**depth) + 1e-10
        prev = (result.lower, result.upper)
    assert result.upper == pytest.approx(truth)
    assert result.clock == (0.0, 0.5, 0.5, 3.0)


def test_maximal_time_error_and_last_value_are_enforced():
    args = series([0, 0, 1, 8], [0, 1, 2, 3])
    for d, truth in [(0.0, 9.0), (0.5, 8.5), (2.0, 25 / 3)]:
        r = bracket(*args, width=d, depth=0)
        assert r.unaltered == 9
        assert r.lower == r.upper == truth
        assert r.clock[0] == 0 and r.clock[-1] == 3.0
        assert np.max(abs(args[0] - r.clock)) <= d
    assert bracket(*series([0, 2], [0, 0]), width=10).lower == 4


def test_shared_clock_in_multiple_outputs_with_different_units():
    t = [0, 1, 2]
    # Individually both could be perfect at distinct middle times. Jointly
    # both residuals have magnitude one in the optimal scaled solution.
    result = bracket(
        t,
        {"a": [10, 10, 12], "b": [3, 7, 7]},
        {"a": [10, 11, 12], "b": [3, 5, 7]},
        {"a": 1, "b": 2},
        width=2,
    )
    assert result.lower == result.upper == result.unaltered == 0.5


def test_small_irregular_grids_and_exhaustive_discrete_minima():
    rng = np.random.default_rng(331)
    for _ in range(12):
        t = np.cumsum(rng.uniform(0.5, 1.5, 5))
        x, y = rng.normal(size=(2, 5))
        d = float(rng.uniform(0.5, 2.0))
        q = bracket(t, {"a": x}, {"a": y}, {"a": 1.0}, width=d, depth=1)
        knots = np.unique(np.concatenate([t, (t[1:] + t[:-1]) / 2, t - d, t + d]))

        def feasible(times, t=t, d=d):
            return all(
                abs(a - b) <= d + 1e-12 and t[0] <= a <= t[-1]
                for a, b in zip(times, t[1:-1], strict=True)
            )

        exhaustive = min(
            np.mean((x[1:] - np.interp([*s, t[-1]], t, y)) ** 2)
            for s in combinations_with_replacement(knots, 3)
            if feasible(s)
        )
        assert q.lower <= exhaustive + 1e-9
        assert q.upper >= exhaustive - 1e-9
        assert q.upper == pytest.approx(
            np.mean((x[1:] - np.interp(q.clock[1:], t, y)) ** 2)
        )
        assert q.upper <= q.unaltered + 1e-9


def test_rejects_nonphysical_or_unaligned_requests():
    a = series([0, 1, 2], [0, 1, 1])
    for w in (-1, float("nan")):
        with pytest.raises(ValueError):
            bracket(*a, width=w)
    with pytest.raises(ValueError):
        bracket([0, 2, 1], *a[1:], width=2)
    with pytest.raises(ValueError):
        bracket(*a[:2], {"b": [0, 1, 2]}, a[-1], width=2)
    with pytest.raises(ValueError):
        bracket(*a[:2], {"a": [0, 1]}, a[-1], width=2)
    with pytest.raises(ValueError):
        bracket(*a[:3], {"a": 0}, width=2)


def test_study_keeps_all_records_and_separate_units():
    from scripts.graph_retiming import study

    sample = {
        "t": [0.0, 2.0, 4.0],
        "sd": {"a": 0.5},
        "observed": {"a": [1.0, 1.0, 2.0]},
        "curves": {"prior": {"a": [1.0, 1.0, 1.0]}, "v4": {"a": [1.0, 1.0, 2.0]}},
        "fold": "f",
    }
    record = study.one(sample)
    means = study.means({"a": record, "b": record})
    assert set(means["v4"]) == {"0.01", "0.05", "0.1", "0.15", "1.0"}
    assert means["prior"]["0.05"]["lower"] == 2.0
    assert means["v4"]["0.05"]["upper"] == 0.0
    with pytest.raises(ValueError, match="coverage"):
        study.means({"a": record, "b": {"results": {}}})


def test_brackets_contain_continuous_optimum_for_irregular_multitarget_curves():
    """An independent two-knot solver enumerates every piece of the interpolant."""
    from itertools import product

    rng = np.random.default_rng(911)
    for trial in range(24):
        t = np.cumsum(rng.uniform(0.15, 2.5, 4))
        y, p = rng.normal(size=(2, 4, 3))
        if trial % 3 == 0:
            p[1] = p[2]
        s = rng.uniform(0.1, 10, size=3)
        d = rng.uniform(0.05, t[-1] - t[0])

        def position(index, target, lo, hi, t=t, p=p, s=s):
            v = ((p[index + 1] - p[index]) / s) / (t[index + 1] - t[index])
            if v @ v == 0:
                return lo
            return np.clip(t[index] + ((target - p[index]) / s @ v) / (v @ v), lo, hi)

        losses = []
        for i, j in product(range(3), repeat=2):
            if i > j:
                continue
            x, a = max(t[1] - d, t[i]), min(t[1] + d, t[i + 1])
            z, b = max(t[2] - d, t[j]), min(t[2] + d, t[j + 1])
            if a < x or b < z:
                continue
            u = position(i, y[1], x, a)
            v = position(j, y[2], z, b)
            # Only the same segment can reverse the unrestricted projections.
            # In this case the exact constrained optimum lies on the diagonal.
            if u > v:
                assert i == j and z <= a
                u = v = position(i, (y[1] + y[2]) / 2, z, a)
            curve = np.stack([np.interp([u, v, t[-1]], t, c) for c in p.T], axis=1)
            losses.append(np.mean(((y[1:] - curve) / s) ** 2))
        exact = min(losses)
        delta = max(np.sqrt((np.diff(p / s, axis=0) ** 2).mean(axis=1)))
        prev = (0, np.inf)
        for r in (0, 2, 4):
            q = bracket(
                t,
                dict(enumerate(y.T)),
                dict(enumerate(p.T)),
                dict(enumerate(s)),
                width=d,
                depth=r,
            )
            assert q.lower <= exact + 1e-9 and exact <= q.upper + 1e-9
            assert q.lower + 1e-9 >= prev[0] and q.upper <= prev[1] + 1e-9
            assert np.sqrt(q.upper) - np.sqrt(q.lower) <= delta / (2**r) + 1e-9
            prev = (q.lower, q.upper)
