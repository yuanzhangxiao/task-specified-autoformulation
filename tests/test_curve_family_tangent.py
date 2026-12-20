"""The cheap screening derivative must follow the actual integration path."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import tangent as calc
from scripts.protected_response import _engine
from tests.test_candidate_fitting import _case

pytest.importorskip("casadi")


def coupled():
    c, s, t = _case()
    g, f = s["graph"], s["formula"]
    g["sources"]["y"] += ["y", "L"]
    g["variable_types"]["L"] = "differential"
    g["initializers"]["L"] = {"mode": "value", "scope": "shared_training"}
    g["sources"]["L"] = ["d", "L"]
    f["initializers"]["L"] = "q"
    f["equations"]["L"] = "d-exp(rate)*L"
    f["parameters"].update(q=0.1, rate=-1.2)
    f["equations"]["y"] += "+L+q*L+0.2*tanh(y)"
    return c, s, t


@pytest.mark.parametrize("parts", [2, 4])
def test_analytic_perturbation_vs_full_nonlinear_difference(parts):
    c, s, t = coupled()
    t[1]["time"] = [0, 1.1, 1.2, 4]
    t[-1]["time"].append(3.2)
    for kind in ("targets", "inputs"):
        for v in t[-1][kind].values():
            v.append(v[-1])
    e = _engine(c, s, t, 100, parts)
    assert "q" not in calc.gains(e) and "rate" not in calc.gains(e)
    seq = calc.stages(e, sorted(s["graph"]["sources"]["y"]))
    forms = ["d*tanh(L)", "sin(y)*L", "exp(-(u**2))*v"]
    slopes = seq.columns(forms)

    def curves(f, h):
        child = deepcopy(s)
        formula = child["formula"]
        formula["equations"]["y"] += f"+newGain*({f})"
        formula["parameters"]["newGain"] = h
        engine = _engine(c, child, t, 100, parts)
        return np.hstack(
            [a[0, 1:] for a, _ in engine.model.run(engine.records, engine.start)]
        )

    for i, expr in enumerate(forms):
        step = 1e-5
        actual = (curves(expr, step) - curves(expr, -step)) / (2 * step)
        np.testing.assert_allclose(slopes[:, i], actual, rtol=1e-6, atol=1e-8)
    altered = deepcopy(t)
    altered[0]["targets"]["y"][2] += 1.9
    second = calc.stages(_engine(c, s, altered, 100, parts), seq.drivers)
    np.testing.assert_array_equal(slopes, second.columns(forms))


def test_feedback_and_shared_coefficients_do_not_leak():
    c, s, t = coupled()
    s["graph"]["sources"]["L"].append("y")
    s["formula"]["equations"]["L"] += "+y"
    assert not calc.eligible(s, "y")
    with pytest.raises(ValueError, match="coupled"):
        calc.stages(_engine(c, s, t, 100, 2), ["L"])


def test_projected_gain_beyond_competing_coefficients():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(150, 4))
    r = rng.normal(size=150)
    z = np.c_[a[:, 1], a[:, 1] + a[:, 2], np.zeros(150), rng.normal(size=(150, 3))]

    def ls_loss(matrix):
        step = np.linalg.lstsq(matrix, r, rcond=None)[0]
        return np.linalg.norm(matrix @ step - r) ** 2

    for block in [a, np.c_[a, a], np.empty((150, 0))]:
        gains = calc.project(r, block, z)
        oracle = [ls_loss(block) - ls_loss(np.c_[block, v]) for v in z.T]
        np.testing.assert_allclose(gains, oracle, atol=1e-11)
