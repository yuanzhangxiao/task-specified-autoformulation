"""The optimizer only gets evidence for the fitting complements."""

import numpy as np
import pytest

from scripts.peak_preservation.dominance import Violations


def probe():
    values = np.array([0.0, 0.0, 1.0, 0.84, 0.15, -0.99, 0.0])
    rows = [
        {
            "trajectory_id": str(i),
            "time": list(range(len(values))),
            "targets": {"out": (i * values).tolist()},
        }
        for i in (0, 1)
    ]
    evidence = {
        "target": "out",
        "start": 1,
        "on": "1",
        "off": "0",
        "observed": 1.0,
        "shape": {"window": [2, 3]},
        "informative": True,
        "adequate": True,
        "resolved": True,
    }
    y = np.zeros((2, len(values), 1, 2))
    y[1, :, 0, 0] = values
    return rows, evidence, y


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_opposite_excursion_can_reverse_the_dominant_peak(sign):
    rows, evidence, y = probe()
    rows[1]["targets"]["out"] = (sign * y[1, :, 0, 0]).tolist()
    check = Violations(rows, ["out"], [evidence | {"observed": sign}])
    y *= sign
    assert not check.block(y).any()
    y[1, 5, 0, 0] = -sign * 1.01
    y[1, 5, 0, 1] = -sign
    a = check.block(y)
    assert np.count_nonzero(a[:, 0]) == 1
    assert a[-1, 0] == pytest.approx(0.011)
    assert a[-1, 1] == pytest.approx(1.0)
    y[1, 3, 0, 0] = sign * 1.1
    assert not check.block(y).any()


def test_active_penalty_tangents_and_policy_weights():
    rows, pair, y = probe()
    checks = [pair, pair | {"adequate": False, "resolved": False}]
    c = Violations(rows, ["out"], checks)
    y[..., 1] = np.random.default_rng(3).normal(size=y[..., 0].shape)
    y[1, 2, 0, 0] = 2.1
    y[1, 5, 0, 0] = -2.6
    actual = c.block(y)
    assert (actual[::2, 0] > 0).all() and (actual[1::2] == 0).all()
    assert np.allclose(c.block(y, other=0.2)[1::2], actual[::2] * 0.2)

    def perturb(h):
        q = y.copy()
        q[..., 0] += h * y[..., 1]
        return c.block(q)[:, 0]

    assert np.allclose(actual[:, 1], (perturb(1e-6) - perturb(-1e-6)) / 2e-6)


def test_no_uninformed_constraint_and_reject_changed_observations():
    rows, pair, y = probe()
    assert Violations(rows, ["out"], []).block(y).shape == (0, 2)
    with pytest.raises(ValueError, match="measured peak"):
        Violations(rows, ["out"], [pair | {"observed": -1.0}])
    with pytest.raises(ValueError, match="outside"):
        Violations(rows, ["out"], [pair | {"shape": {"window": [4.0, 6.0]}}])
    with pytest.raises(ValueError):
        Violations(rows, ["out"], [pair], reserve=-1.0)
