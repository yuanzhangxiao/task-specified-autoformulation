"""Check one-sided loss certificates, independent of fitted parameter starts."""

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from scripts.flux_certificate import prepare
from scripts.specification_contrast import whiten


def _system():
    return {
        "graph": {
            "variable_types": {
                "latent": "differential",
                "signal": "algebraic",
                "y": "differential",
            },
            "initializers": {
                "latent": {"mode": "observed_initial", "channel": "x0"},
                "y": {"mode": "observed_initial", "channel": "y"},
            },
            "sources": {
                "latent": ["u", "signal"],
                "signal": ["latent", "threshold"],
                "y": ["signal", "y", "v", "den"],
            },
        },
        "formula": {
            "equations": {
                "latent": "u - signal",
                "signal": (
                    "abs(k)*max(latent-threshold,0)*sqrt(max(latent-threshold,0))"
                ),
                "y": "(v+signal-exp(a)*max(y,0))/den",
            },
            "initializers": {},
            "parameters": {"k": 0.0, "a": 0.0},
        },
    }


def _row():
    return {
        "trajectory_id": "train_one",
        "time": [0.0, 0.25, 1.0, 2.0],
        "covariates": {"threshold": 2.0, "x0": 2.0, "den": 2.0},
        "inputs": {"u": [0.0] * 4, "v": [2.0] * 4},
        "auxiliaries": {},
        "targets": {"y": [1.0, 1.25, 3.0, 6.0]},
    }


def test_hidden_transfer_at_exact_threshold_and_whitening():
    # latent never exceeds its threshold, so y(t) <= 1+t. These distances
    # are independent of all parameter values, including their signs.
    p = prepare(_system(), [_row()], {"y": 2.0})
    assert p.bound() == pytest.approx(2.5 / 3)
    assert p.bound(sd=0.5, length=0) == pytest.approx(10)
    assert 9 <= p.bound(sd=0.5, length=0.1) < 10
    assert p.bound(sd=0.5, length=1e6) == pytest.approx(9)


def test_turning_on_the_transfer_invalidates_only_the_affected_tail():
    s, r = _system(), _row()
    r["inputs"]["u"][-1] = 0.01
    assert prepare(s, [r], {"y": 1.0}).bound() == pytest.approx(1 / 3)
    r["inputs"]["u"][0] = 0.01
    assert prepare(s, [r], {"y": 1.0}).bound() == 0
    # The hidden initial value may not be taken from a fitted vector.
    s["graph"]["initializers"]["latent"] = {"mode": "value"}
    s["formula"]["initializers"]["latent"] = "k"
    assert prepare(s, [_row()], {"y": 1.0}).bound() == 0


@pytest.mark.parametrize("substeps", [1, 3, 8])
def test_discrete_forecast_and_correlated_loss_are_never_too_low(substeps):
    s, r = _system(), _row()
    # The state can cross its threshold late in the trajectory.
    r["inputs"]["u"] = [0.01, 0.1, -0.05, 1.0]
    r["covariates"]["x0"] = 1.65
    p = prepare(s, [r], {"y": 2})
    rollout = solver._Rollout(s["graph"], s["formula"], ["y"], substeps)
    record = rollout.record(solver._rows([r], "train")[0])
    t = np.array(r["time"])
    assert p.bound() > 0
    for params in ([0.0, -2.5], [-3.0, 1e3], [1.5, 5.0]):
        y = rollout.run([record], params)[0][0].ravel()
        e = (y[1:] - r["targets"]["y"][1:]) / 2
        assert p.bound() <= np.mean(e**2)
        for length in [0, 0.2, 1.5]:
            w = whiten(t[1:], e[:, None], 0.3, length * t[-1])
            assert p.bound(sd=0.3, length=length) <= np.sum(w**2)


def test_loss_weighting_lower_limits_and_unknown_derivative():
    short, long = _row(), _row()
    short.update(
        trajectory_id="train_short",
        time=[0.0, 1.0],
        inputs={"u": [0.0, 0.0], "v": [0.0, 0.0]},
        targets={"y": [1, 7]},
    )
    p = prepare(_system(), [short, long], {"y": 1})
    assert p.bound() == pytest.approx((36 + 10 / 3) / 2)
    s = _system()
    # A negative denominator reverses the sign of the proved derivative.
    short["covariates"]["den"] = -2.0
    assert prepare(s, [short], {"y": 1}).bound() == 0
    short["targets"]["y"] = [1, -1]
    assert prepare(s, [short], {"y": 1}).bound() == pytest.approx(4)
    short["covariates"]["den"] = 0.0
    assert prepare(s, [short], {"y": 1}).bound() == 0
    # Unproved signs do not justify a bound, even if a starts at zero.
    s["formula"]["equations"]["y"] = "(v+signal-a*y)/den"
    assert prepare(s, [long], {"y": 1}).bound() == 0


def test_invalid_law_split_and_formula():
    s, r = _system(), _row()
    p = prepare(s, [r], {"y": 1})
    for kw in [{"sd": 0}, {"sd": 1, "length": -1}, {"length": 1}]:
        with pytest.raises(ValueError):
            p.bound(**kw)
    with pytest.raises(ValueError):
        prepare(s, [r], {"y": 0})
    with pytest.raises(ValueError, match="train"):
        prepare(s, [r | {"trajectory_id": "val_case"}], {"y": 1})
    s["formula"]["equations"]["y"] = "unknown(v)"
    with pytest.raises(ValueError):
        prepare(s, [r], {"y": 1})
