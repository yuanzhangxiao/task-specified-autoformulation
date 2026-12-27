"""Guarantees apply to actual samples, including ties and the last sample."""

from itertools import product

import numpy as np
import pytest

from scripts.flow_verifier.features import Bound, assess, bounds, point_errors


def test_disconnected_compatible_times_and_uneven_clocks():
    s = bounds([-1, 0, 8.2, 12], [-4.5, 0, 5, 0], 0.4)
    assert s.times == (-1.0, 8.2)
    assert s.test(Bound("time", 0, 1))["status"] == "conflict"
    assert s.test(Bound("time", 6, 9))["status"] == "unresolved"
    assert s.test(Bound("time", -1, 9))["status"] == "consistent"
    assert s.test(Bound("time", 0, 1, "forbidden"))["status"] == "consistent"
    assert s.test(Bound("time", 6, 9, "forbidden"))["status"] == "unresolved"


def test_possible_zero_peak_and_flat_tail():
    s = bounds([1, 2], [0, 0.2], 0.3)
    assert s.recovery is None and not s.times
    assert s.test(Bound("recovery", 0, 1))["status"] == "unresolved"
    assert s.test(Bound("peak", 0.6, 1))["status"] == "conflict"
    assert bounds([0, 2], [0, 5], 1).recovery == (0, 0)
    assert bounds([0, 2, 3], [0, 5, 5], 1).recovery == pytest.approx((0, 1 / 3))


def test_exact_image_of_boxes_including_peak_at_end():
    t = [2.0, 3.2, 7.0, 8.1]
    for x in product([-1.2, 0.0, 0.5], repeat=4):
        s = bounds(t, x, 0.18)
        z = [np.maximum(0, np.abs(x) - 0.18), np.abs(x) + 0.18]
        alternatives = np.array(list(product(*zip(*z, strict=True))))
        r = alternatives.max(axis=1)
        assert s.peak == pytest.approx([min(r), max(r)])
        if s.peak[0] == 0:
            continue
        fractions = 1 - alternatives[:, -1] / r
        assert s.recovery == pytest.approx((min(fractions), max(fractions)))
        assert s.times == tuple(np.asarray(t)[(alternatives == r[:, None]).any(axis=0)])


def test_data_and_fit_can_disagree():
    out = assess([1, 2, 3], [0, 5, 4], [0, 5, 0], 0.05, Bound("recovery", 0.8, 1))
    assert out["status"] == "consistent" and out["data_challenge"]
    assert not bounds([1, 2], [0, 5], 1).test(Bound("peak", 1, 2, "optional"))[
        "binding"
    ]
    diff = point_errors([1, 2, 3], [0, 5, 4], [0, 5, 0], 0.1)
    assert diff["within_time"] and diff["within_peak"] and not diff["within_recovery"]


@pytest.mark.parametrize(
    "args",
    [
        ([0, 0], [1, 2], 0),
        ([0, 1], [1, np.nan], 0),
        ([0, 1], [1, 2], -1),
        ([1], [1], 0),
        ([0, 1], [1, 2], True),
    ],
)
def test_malformed_samples(args):
    with pytest.raises(ValueError):
        bounds(*args)


@pytest.mark.parametrize(
    "args",
    [
        ("recovery", 0, 2),
        ("time", 3, 2),
        ("peak", 1, np.inf),
        ("x", 0, 2),
        ("peak", 1, 2, "hard"),
        ("peak", True, 2),
    ],
)
def test_malformed_bounds(args):
    with pytest.raises(ValueError):
        Bound(*args)
