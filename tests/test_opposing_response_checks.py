from __future__ import annotations

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.opposing_response import field, fit, proposal, study
from scripts.orion_cycles import search
from scripts.orion_feedback.data import Event
from scripts.readout_mesh import resolution


def example():
    t = np.linspace(0.0, 3.7, 61)
    data = [Event(t, np.sin(f * t), t * 0.05 + f) for f in (0.75, 2.0)]
    old = search.initial(False, 1, 0.7)
    p = np.array(fit.seed(data, old, True)["point"])
    return data, old, p


def test_continuation_ends_and_sensitivities():
    events, old, p = example()
    sim = fit.Continuation(events, old)
    sim.signals[:, 5] = 0.0
    actual, _ = sim.evaluate(p)
    reference = np.concatenate(
        [resolution.replay("cycle", e, old, 1)[:, -1] for e in events]
    )
    assert np.allclose(actual, reference, atol=1.0e-10)
    sim.signals[:, 5] = 1.0
    y, j = sim.evaluate(p)
    expected = np.concatenate([field.replay(e, p, 1)[:, -1] for e in events])
    assert np.allclose(y, expected, atol=1e-11)
    for d in np.eye(len(p)):
        dy = (sim.evaluate(p + d * 1.0e-6)[0] - sim.evaluate(p - d * 1.0e-6)[0]) / (
            2.0e-6
        )
        np.testing.assert_allclose(dy, j @ d, atol=1.0e-6, rtol=1.0e-6)
    with pytest.raises(ValueError, match="continuation"):
        fit.refine(sim, p, True, 1.3, 1)
    q = fit.refine(sim, p, False, 1.0, 3, locked=True)
    assert q["point"][1] == old[1] and all(q["point"][i] == 0 for i in field.QUICK)


def test_scale_domain_seal_and_no_future_values():
    events, _, p = example()
    m = {
        "target": "out",
        "input": "in",
        "scales": {
            "input": 2.0,
            "time": 1.0,
            "input_origin": 0.0,
            "output_origin": 1.0,
            "output": 1.0,
        },
        "protocol": field.VERSION,
        "orientation": [-1, 1],
        "parameters": dict(zip(field.NAMES, p.tolist(), strict=True)),
        "equations": field.equations(),
    }
    m["artifact_sha256"] = content_hash(m)
    task = {
        "inputs": {"in": events[0].u.tolist()},
        "time": events[0].t.tolist(),
        "initial": {"out": 0.8},
        "auxiliaries": {},
        "covariates": {},
    }
    curve, gap = study.predict(m, task)
    assert gap < 1e-5 and curve["out"][0] == 0.8
    task["inputs"]["in"][36:] = [1.0] * (len(task["time"]) - 36)
    changed = study.predict(m, task)[0]
    np.testing.assert_allclose(
        curve["out"][:36], changed["out"][:36], rtol=0, atol=1e-8
    )
    assert curve["out"][-1] != changed["out"][-1]
    with pytest.raises(ValueError):
        study.predict(m, task | {"targets": curve})
    m["parameters"]["memory_rate"] = -1.0
    with pytest.raises(ValueError, match="seal"):
        study.predict(m, task)
    with pytest.raises(ValueError, match="bounds"):
        field.parameters(m)


def test_boundaries_selection_and_overlap(tmp_path):
    _, _, p = example()
    for j in (-1, 1):
        v = field.field((j / p[9], j, j, 0.0), -100 * j, p)
        assert all(d * j <= 0 for d in v[:3])

    def trial(risk, level, aligned):
        return {"report": {"level": level, "risk": risk, "aligned": [aligned]}}

    trials = {
        "parent": trial(1.0, 1.0, True),
        "reversed": trial(0.1, 0.05, False),
        "too_sensitive": trial(2.0, 0.2, True),
    }
    assert proposal.select(trials) == "parent"
    trials["sound"] = trial(0.8, 0.45, True)
    assert proposal.select(trials) == "sound"
    with pytest.raises(ValueError, match="separate"):
        study.run(tmp_path, tmp_path / "results", [tmp_path / "old"], 1)
