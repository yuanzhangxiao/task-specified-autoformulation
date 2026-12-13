"""Peak objective weights and refusal to trade off individual training events."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.research import peak_recovery_probe as probe
from autoformalism.research.recovery_peak_timing import timing
from autoformalism.research.trajectory_function_fitting import _rows
from tests.test_recovery_peak_timing import _event


def _objective(monkeypatch, bad=False):
    rows, curves = zip(
        _event(0), _event(1, onset=10), _event(2, grams=150), strict=True
    )
    info = timing(list(rows), list(curves))
    if bad:
        info["events"]["train_0"]["observed_time"] = 5
    e = SimpleNamespace(
        rows=_rows(list(rows), "train"),
        obs=np.array([np.concatenate([r["targets"]["I"] for r in rows])]),
    )

    def init(self, engine, item):
        self.size, self.channel = engine.obs.size, 0
        self.pooled, self.pairs = np.ones_like(engine.obs), []

    monkeypatch.setattr(probe.ResponseObjective, "__init__", init)
    return probe.PeakObjective(e, {}, info), e


def test_centered_shape_and_repeated_dose_weights(monkeypatch):
    obj, e = _objective(monkeypatch)
    errors = np.ones_like(e.obs)
    assert not obj.residual(errors, True)[errors.size :].any()
    assert obj.residual(errors, False).size == errors.size
    errors[0, obj.indices[:, 0]] += 1
    trial = obj.residual(errors, True)
    assert trial.size == obj.size
    loss = np.sum(trial[errors.size :].reshape(3, 4) ** 2, axis=1) / errors.size
    np.testing.assert_allclose(loss, probe.WEIGHT * np.array([0.25, 0.25, 0.5]))
    with pytest.raises(ValueError, match="neighborhood"):
        _objective(monkeypatch, bad=True)


def _branch(error):
    return {
        "passed": True,
        "timing": {
            "groups": {"a": {"events": ["t"]}},
            "events": {"t": {"error_minutes": error}},
        },
    }


def test_both_branches_and_event_regressions():
    baseline = {"metrics": {"by_event": {"t": 0.02}}}
    fit = baseline | {"reliable": True}
    early = [_branch(-20)] * 2
    improved = [_branch(-4), _branch(6)]
    assert probe.check(baseline, fit, early, improved)["supported"]
    assert not probe.check(baseline, fit, early, [_branch(None), _branch(5)])[
        "supported"
    ]
    assert not probe.check(baseline, fit, early, [_branch(25), _branch(4)])["supported"]
    assert not probe.check(baseline, fit | {"reliable": False}, early, improved)[
        "supported"
    ]
    trial = fit | {"metrics": {"by_event": {"t": 0.023}}}
    assert probe.check(baseline, trial, early, improved)["regressions"] == ["t"]
    with pytest.raises(ValueError, match="Different"):
        probe.check(baseline, {"metrics": {"by_event": {}}}, early, improved)
