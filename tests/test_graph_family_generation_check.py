"""Only the known development controls can produce these new synthetic targets."""

import numpy as np
import pytest

from scripts import graph_transfer_check as transfer
from scripts.graph_family import generation_check as check
from scripts.orion_probe import fixture


def test_adapters_agree_with_published_training_rows():
    rotation = transfer.example("rotating", False, 0, answer=True)
    sample = fixture.TRAIN[1]
    feedback = fixture.request(sample)
    y = fixture.integrate(sample)
    np.testing.assert_allclose(check.generate("feedback", feedback), y, atol=1e-7)
    assert check.verify("rotation", [rotation])[1] < 1e-6
    with pytest.raises(ValueError, match="Generator"):
        check.verify("feedback", [rotation])
    with pytest.raises(ValueError):
        check.generate("unsupported", feedback)


def test_risk_reports_failures_and_pair_direction():
    good = {"nmse": 0.2, "review": False}
    poor = {"nmse": 0.5, "review": False}
    partial = check.report([good, {"failure": "no integration"}])
    assert partial["mean"] is None and partial["failed"] == 1
    results = {
        k: {"shape": k, "loss": {"a": good, "b": poor}} for k in check.schedules.SHAPES
    }
    score = check.compare(results, {"fit_only": "b", "comparison": "a"})
    assert score["comparison"]["won"] == len(results) and score["fit_only"]["won"] == 0
