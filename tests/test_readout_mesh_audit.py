"""Refinement can change resolution but must never change parameters."""

import numpy as np
import pytest

from scripts.orion_cycles import model as f
from scripts.readout_mesh import study

pytest.importorskip("casadi")


def test_no_reoptimization_and_causal_requests():
    t = np.linspace(0, 6, 61)
    rows = [
        {
            "trajectory_id": f"record{i}",
            "time": t.tolist(),
            "targets": {"g": np.cos(t * 0.58).tolist()},
            "inputs": {"p": (a * np.sin(t)).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        for i, a in enumerate((0.5, 1.0, -0.25))
    ]
    src, dest, scales, raw = f.prepare(rows)
    _, signs = f.phase._oriented(raw)
    p = f.search.initial(1.5, 1.0, 0.42)
    start = f._seal(
        {
            "input": src,
            "target": dest,
            "protocol": f.VERSION,
            "equations": f.equations(),
            "scales": scales,
            "orientation": list(signs),
            "parameters": dict(zip(f.NAMES, p.tolist(), strict=True)),
            "work": {},
            "converged": False,
        }
    )
    steps = [{"point": p.tolist(), "nfev": 4, "converged": False}] * 2
    fresh = study._recover("cycle", rows, start, steps)["model"]
    assert fresh["parameters"] == start["parameters"]
    assert fresh["work"] == {"additional_evaluations": 8}
    event = study.inputs(rows[0])
    y = study.resolution.predict("cycle", fresh, event)["values"]
    expected = study.replay.loop(fresh, event, inhibitor=True)
    np.testing.assert_allclose(y, expected["g"], atol=1.0e-5)
    with pytest.raises(ValueError):
        study.resolution.predict("cycle", fresh, event | {"targets": {"forbidden": 3}})
    assert "failure" in study._recover("cycle", rows, start, [{"error": "No point"}])
    with pytest.raises(ValueError):
        study._recover("cycle", rows, start | {"target": "bad"}, steps)
