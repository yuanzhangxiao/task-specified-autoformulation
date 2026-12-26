"""Sensitivity, convergence, cost and failure behavior on invented inputs."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.process_evidence import coordinates, loss
from scripts.stationary_control import fitting
from scripts.stationary_control.control import Stationary
from tests.test_process_evidence_coordinates import single


def fixture():
    b = single()
    law = coordinates.Link("linear", "level", "linear", 1.0, "u1", "y1")
    rows = []
    for i, x in enumerate([0, 1, 2]):
        t = np.linspace(0, 1, 61)
        ramp = np.clip((t - 0.1) * 5, 0, 1)
        # A response that subsides while the new level is held.
        rise = (1 - np.exp(-4 * np.minimum(np.maximum(t - 0.1, 0), 0.2))) / 0.8
        y = 2 + x * rise * np.exp(-4 * np.maximum(t - 0.3, 0))
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "inputs": {"drive": (x * ramp).tolist()},
                "targets": {"position": y.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    data = integrate.Data.prepare(b, rows)
    option = {
        "readout": asdict(law),
        "initial": [0.12, 0.11, 0.15],
        "start": 0,
        "focus": False,
        "key": "example",
    }
    control = Stationary(law, float(2 / data.mesh.unit[0]), "positive")
    c = {"citation": "L5", "kind": "adaptation", "source": "u1", "target": "y1"}
    return b, rows, data, option, control, {"strict": [c], "process": [c]}


@pytest.mark.parametrize("focus", [True, False])
def test_known_equilibrium_recovery_and_call_cap(focus):
    b, rows, data, option, rule, claims = fixture()
    pairs = loss.projections(b, rows, claims["process"]) if focus else []
    assert len(pairs) == (2 if focus else 0)
    option["focus"] = focus
    record = fitting.attempt(b, data, option, pairs, rule, budget=32)
    report, work = record["result"], record["diagnostic"]
    assert not report["issues"]
    assert report["loss"] < 1.0e-12
    assert report["theta"][1] == pytest.approx(4 / 60, abs=1e-6)
    assert report["theta"][0] == rule.level * report["theta"][1]
    assert 1 <= work["calls"] <= 32 and 0 < len(work["trials"]) <= 2
    assert work["work"]["whole"]["calls"] == work["calls"]
    assert record == fitting.attempt(b, data, option, pairs, rule, budget=32)
    with pytest.raises(ValueError, match="limit"):
        fitting.attempt(b, data, option, pairs, rule, budget=loss.LIMIT + 1)
    with pytest.raises(ValueError, match="Mismatched"):
        fitting.attempt(b, data, option | {"focus": not focus}, pairs, rule)


def test_total_derivative_including_stationary_return():
    b, _, d, *_ = fixture()
    law = coordinates.Link("odds", "ratio", "mixed", 1.0, "u1", "y1")
    rule = Stationary(law, float(d.mesh.batch.initials[0, 0]), "positive")
    sim = coordinates.Solver(b, law, d.mesh, 4, tangent=True)
    run = fitting.kernel(rule, sim.run)
    q = np.array([0.03, 0.14, 0.5, 0.4, 0.04, 0.2])
    y, jac = run(q)
    np.testing.assert_allclose(y[0, :60], rule.level, atol=1e-14)
    for axis in np.eye(len(q)):
        dt = 1e-6
        fd = (run(q + axis * dt)[0] - run(q - axis * dt)[0]) / (2 * dt)
        np.testing.assert_allclose(jac @ axis, fd, atol=2e-8, rtol=1e-6)


def test_unstable_native_retry_does_not_change_nuisance_scale(monkeypatch):
    b, _, d, option, *_ = fixture()
    spec = coordinates.Link("log", "sat", "linear", 1.0, "u1", "y1")
    option.update(readout=asdict(spec), initial=[1, 0.3, 0.3, 0.7])
    rule = Stationary(spec, 0.5, "positive")
    seen = []

    def failed(self, p):
        seen.append(p)
        return np.full((1, 180), np.nan), np.zeros((1, 180, 4))

    monkeypatch.setattr(coordinates.Solver, "run", failed)
    record = fitting.attempt(b, d, option, [], rule, budget=3)
    assert record["result"]["issues"] == ["no feasible trajectory"]
    assert len(seen) == record["diagnostic"]["calls"] == 3
    for i, pt in enumerate(seen):
        np.testing.assert_allclose(
            pt, [0.15 * 0.25**i, 0.3 * 0.25**i, 0.3 * 0.25**i, 0.7]
        )
