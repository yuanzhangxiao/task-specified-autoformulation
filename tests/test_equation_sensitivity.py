"""Small signed trajectory controls with known conditional optima."""

import json

import numpy as np
import pytest

from autoformalism.research import equation_sensitivity as es
from tests.test_coupled_blocks import _case


def _study(*, base=(), anchor=0.0, bound=1.0, signal=1.0, slacks=None):
    spec, fit, _, _ = _case()
    # An inlet moves the meter, and also moves the initially exact display.
    # The only available compensation is the dynamics of an upstream relay.
    metrics = [
        es.Objective("level/event/meter", np.array([[-0.002, signal, 0.0]]), True),
        es.Objective("level/event/display", np.array([[anchor, 1.0, 1.0]])),
    ]
    return es.rank(
        spec,
        fit,
        ["inlet", "coupling"],
        metrics,
        [-1.0, -1.0],
        [bound, 1.0],
        base=base,
        slacks=slacks,
    )


def test_latent_compensator_has_no_target_effect_on_its_own():
    r = _study()
    assert r["status"] == "nominated" and not r["change_locked_decision"]
    c = r["chosen"]
    assert c["add"] == [["meter"], ["relay"]]
    assert c["reduction"] == pytest.approx(r["loss"])
    assert c["over_subset"] > 0.8 * r["loss"]
    assert c["predicted_loss_change"]["level/event/display"] <= es.ROUND_OFF
    effects = {g["owners"][0]: g["effects"] for g in r["edges"]}
    assert effects["relay"][0]["prediction_rms"] == 0
    assert effects["relay"][1]["loss_gradient_norm"] == 0
    assert effects["relay"][1]["prediction_rms"] > 0
    assert r["scope"]["equations"]["relay"]["role"] == "latent_dynamics"
    json.dumps(r, allow_nan=False)
    assert _study(base=["inlet"])["chosen"]["add"] == [["relay"]]


def test_bounds_tied_subset_and_no_residual_abstention():
    assert _study(bound=0.0)["status"] == "no_local_gain"
    assert _study(slacks=np.array([[0.0, -1.0, 0.0]]))["chosen"] is None
    assert _study(signal=0.0)["status"] == "no_local_gain"
    # A simultaneous improvement of both curves requires only the inlet.
    assert _study(anchor=-0.002)["chosen"]["add"] == [["meter"]]
    assert _study(base=["inlet", "coupling"])["chosen"] is None


def test_incomplete_optimization_cannot_nominate_a_pair(monkeypatch):
    real = es.minimize

    def fail_one(*args, **kwargs):
        result = real(*args, **kwargs)
        if len(result.x) == 1:
            result.success = False
        return result

    monkeypatch.setattr(es, "minimize", fail_one)
    r = _study()
    assert r["status"] == "unresolved" and r["unresolved"] == 2 and r["chosen"] is None


def test_unequal_events_explicit_targets_and_exposed_exclusion():
    x = np.zeros((2, 8, 3))
    x[0, 1, 0] = 1.5
    x[1, 3:6, 0] = 1.0
    x[1, 6:, 0] = 1e5
    x[1, 0, 0] = 1e5
    events = {"short": slice(0, 2), "long": slice(2, 6), "held": slice(6, 8)}
    names = ["a", "b"]
    n, sel, metrics = es.levels(x, names, events, exclude=["held"])
    assert n == "a" and sel == ["long", "short"]
    assert [len(m.tangent) for m in metrics if m.target] == [1, 3]
    assert len(metrics) == 6
    assert es.levels(x, names, events, focus="b", selected=["long"])[:2] == (
        "b",
        ["long"],
    )
    assert es.levels(x[:1], names[:1], events)[1] == ["short"]
    with pytest.raises(ValueError):
        es.levels(x, names, events, exclude=["held"], selected=["held"])
    with pytest.raises(ValueError):
        es.levels(x, names, events, focus="missing")
    with pytest.raises(ValueError):
        es.levels(x, names, events | {"long": slice(1, 5)})
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        es.levels(x, names, events)


def test_rejects_stale_graph_missing_guards_and_initializer_release():
    spec, fit, _, _ = _case()
    x = es.Objective("row", np.ones((2, 2)), True)
    for kwargs in ({"base": ["seed"]}, {"slacks": np.array([[-0.1, 2.0]])}):
        with pytest.raises(ValueError):
            es.rank(spec, fit, ["seed"], [x], [-1.0], [1.0], **kwargs)
    for m in (
        [x, x],
        [es.Objective("row", x.tangent)],
        [],
        [es.Objective("x", np.ones((2, 3)), True)],
    ):
        with pytest.raises(ValueError):
            es.rank(spec, fit, ["inlet"], m, [-1.0], [1.0])
    fit["parameters"]["inlet"] = 4.0
    fit["formula_sha256"] = "stale"
    assert es.rank(spec, fit, ["inlet"], [x], [-1.0], [1.0])["status"] == "withheld"
