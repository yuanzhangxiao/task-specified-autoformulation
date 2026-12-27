"""Common differential and readout ports retain the fixed preparation."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.mechanism_effects.system import fitted
from scripts.process_evidence import coordinates
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_coordinates import varying


def record(model, p):
    k = "readout" if isinstance(model, coordinates.Link) else "model"
    return {"option": {k: asdict(model)}, "result": {"issues": [], "theta": p}}


def test_ode_with_shared_hidden_start():
    rows, m = oscillator()
    b = brief()
    data = integrate.Data.prepare(b, rows)
    p = np.ones(integrate.Field.build(b, m).count)
    doc = record(m, p)
    model = fitted(b, data.mesh, doc)
    assert model.measured == 1 and model.z == len(m.z)
    assert not model.start[1:].any()
    assert model.delta.size == sum(len(r["time"]) - 1 for r in rows)
    with pytest.raises(ValueError, match="grid"):
        replace(model, delta=-model.delta)
    with pytest.raises(ValueError, match="eligible"):
        fitted(b, data.mesh, record(m, p) | {"option": {}})
    with pytest.raises(ValueError, match="coefficient"):
        fitted(b, data.mesh, record(m, []))


def test_static_ports_are_separate_from_the_driver():
    b, _, data = varying()
    law = coordinates.Link("odds", "ratio", "mixed", 2.0, "u1", "y1")
    spec = fitted(b, data.mesh, record(law, np.ones(len(law.names))))
    assert spec.sources == ("u1",) and spec.measured == 0
    assert spec.z == 1 and spec.observation is not None
    assert spec.signals.numel() == 3
    assert np.array_equal(spec.left[0, spec.reset], spec.right[-1, spec.reset])
    assert np.array_equal(spec.left[1:], spec.right[1:])
    broken = spec.left.copy()
    broken[1, -1] += 1
    with pytest.raises(ValueError, match="Discontinuous"):
        replace(spec, left=broken)
