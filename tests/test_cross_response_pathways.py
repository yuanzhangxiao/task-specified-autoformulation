"""Recover both switches and guard against mixed input changes."""

import numpy as np
import pytest

from scripts.cross_response import audit, controls, measure, pathways, structure


def test_switches_partition_influence_without_changing_parent():
    model, train, _ = controls.fixture(0.0)
    ref, curves = audit.baseline(model, train)
    p = measure.priorities(ref)[0]
    info = pathways.attribute(model, train, curves, p, ["indicator"])
    assert info["edges"] == {"upstream": ["indicator"], "private": ["displacement"]}
    assert info["at_peak"]["private"] == pytest.approx(p["predicted"])
    np.testing.assert_allclose(info["upstream"], 0.0, atol=1e-12)
    structure.verify(model)
    with pytest.raises(ValueError, match="distinct"):
        pathways.attribute(model, train, curves, p, [p["target"]])
    train[-1]["inputs"]["drift"][3] += 0.1
    with pytest.raises(ValueError, match="isolated"):
        pathways.attribute(model, train, curves, p, ["indicator"])
