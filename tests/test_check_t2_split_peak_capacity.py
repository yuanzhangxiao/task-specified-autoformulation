"""Test the affine reduction, original coefficient bounds and peak constraints."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import check_t2_split_peak_capacity as study
from tests.test_t2_meal_peak_revision import parent


def test_affine_profile_reproduces_original_dynamics_at_nonzero_gains():
    row, ep = parent("secretion")
    ep = ep | {"mode": "routed"}
    ep["parameters"].update(i_meal=1.2, i_glucose=0.8, i_egp=-0.6)
    ref = ep["reference"]
    f = study.study.engine.base._forcing(ref, [row], 2)
    t = row["time"]
    dense = np.linspace(t[0], t[-1], f.meal.shape[1])
    gp = f.g0[:, None] + 30 * (1 - np.exp(-dense[None] / 10))
    gm, gs = ref["normalizers"]["Gp"]
    z0 = (f.g0[0] - gm) / gs
    p = ep["parameters"]
    offset = p["i_offset"] + p["i_glucose"] * z0
    b, columns = study.insulin_basis(
        ep,
        f,
        gp,
        np.exp(p["log_tau_insulin"]),
        np.exp(p["log_tau_delay"]),
        offset,
        p["i_egp"],
    )
    expected = study.conditional.conditional_insulin(ep, f, gp)[:, :: f.substeps]
    np.testing.assert_allclose(b + columns @ [1.2, 0.8], expected, atol=1e-10)
    other = deepcopy(row)
    other["targets"]["Gp"][0] += 1
    f = study.study.engine.base._forcing(ref, [row, other], 2)
    with pytest.raises(ValueError, match="equal initial glucose"):
        study.insulin_basis(ep, f, gp, 10, 10, offset, -0.6)


def test_minimax_honors_parameter_domain_and_joint_anchors():
    spec = dict.fromkeys(("i_meal", "i_glucose", "i_offset"), (0, 0, 3))
    b = np.zeros((1, 3))
    x = np.array([[[0, 0], [1, 0], [0, 1]]])
    truth = np.array([[0, 2, 2]])
    args = (truth, b, x, np.ones(1), 1.0, 1.0, spec)
    # offset=1-glucose_gain >=0 bounds the gain by 1 and the best error below by 1.
    sol = study.minimax(*args, [])
    assert sol[2] == pytest.approx(1.0) and sol[1] == pytest.approx(1.0)
    assert study.minimax(*args, [(0, 2, 0, 1.1)]) is None
    with pytest.raises(ValueError, match="two ordered"):
        study.landmark_rows(np.array([0, 1]), [1, 2], [], 0)


def test_peak_timing_and_height_are_independent_of_waveform_optimum():
    row, _ = parent("secretion")
    t = np.asarray(row["time"])
    peaks = 80 * np.exp(-(((t - 40) / 10) ** 2)) + 100 * np.exp(-(((t - 80) / 10) ** 2))
    truth = (20 + peaks)[None]
    y = (20 + 0.5 * peaks)[None]
    results = study.contents(y, truth, t, [row], np.array([7.0]))
    m = next(iter(results.values()))
    assert m["forecast"] == m["observed"] and m["timing"] and not m["both_heights"]
    assert m["max_abs_error"] >= 50
