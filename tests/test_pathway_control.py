"""A second numerical implementation of the intervention examples."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.pathway_assessment.control import (
    DT,
    REJOIN,
    SD,
    N,
    design,
    facts,
    schedules,
    traces,
)


def _solve(controls):
    def field(_time, flat, current):
        r, z, v, g1, g2, g3 = flat.reshape(6, 4)
        u, w, h = current.T
        return np.r_[
            u - r + h,
            r - 2 * z,
            u - 2 * v,
            1.4 * w - 0.5 * g1 - 0.7 * z,
            1.4 * w - 0.5 * g2 - 0.7 * (r - v),
            1.4 * w - 0.5 * g3 - 0.7 * z - 0.2 * r,
        ]

    s = np.zeros(24)
    values = []
    for current in controls.swapaxes(0, 1):
        ans = solve_ivp(
            field, (0, DT), s, args=(current,), method="DOP853", atol=1e-13, rtol=1e-12
        )
        assert ans.success
        s = ans.y[:, -1]
        values.append(s.reshape(6, 4))
    return np.array(values).transpose(1, 2, 0)


@pytest.mark.parametrize("controlled", [True, False])
def test_flows_and_paired_physics(controlled):
    d = design(measured=True, controlled=controlled)
    r, z, v, g1, g2, g3 = _solve(schedules(controlled))
    estimates = {
        "serial_1": (g1, 0.7 * z),
        "parallel_1": (g2, 0.7 * (r - v)),
        "mixed_1": (g3, 0.7 * z + 0.2 * r),
        "supply_1": (g1, 0 * r),
    }
    for b in d.bank:
        if b.name not in estimates:
            continue
        coef = [0.7, 0.2, 1.4] if b.name == "mixed_1" else [0.7, 1.4]
        actual = SD * (b.mu + b.loadings @ coef)
        g, loss = estimates[b.name]
        np.testing.assert_allclose(actual.reshape(3, 4, N), [r, g, loss], atol=2e-12)
    j = REJOIN - 1
    assert np.max(abs(r[3, j:] - r[2, j:])) < 1e-12
    if controlled:
        assert abs(g2[3, j] - g2[2, j]) > 0.01
        assert abs(z[3, j] - z[2, j]) > 0.1
    else:
        np.testing.assert_allclose(r - v, z, atol=1e-12)
        np.testing.assert_allclose(g1, g2, atol=1e-12)


def test_mechanism_is_distinct_from_a_stock_path_and_from_an_input():
    d = design(measured=False, controlled=True)
    assert [
        b.name for b, yes in zip(d.bank, d.labels["delayed_loss"], strict=True) if yes
    ] == ["serial_0", "serial_1", "mixed_0", "mixed_1"]
    assert d.stock_lag[8] and not d.labels["delayed_loss"][8]
    assert np.array_equal(d.bank[5].loadings, d.bank[9].loadings)
    assert not np.array_equal(d.bank[5].loadings, d.bank[7].loadings)
    with pytest.raises(ValueError):
        facts("unregistered", True)


def test_paired_design_only_changes_one_control():
    base = schedules(False)
    active = schedules(True)
    assert np.array_equal(base[:, :, :2], active[:, :, :2])
    assert np.array_equal(base[2], base[3])
    assert traces(True).shape == (7, 4, N)
