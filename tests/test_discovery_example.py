"""A standalone numerical task with unidentifiable internal dynamics."""

import json

import numpy as np
import pytest

from scripts import discovery_example as example
from scripts.model_discovery import channels, forecast, inputs


def test_equal_outputs_for_arbitrary_ramps():
    u = np.random.default_rng(28).normal(size=(7, 111))
    a, y = example.simulate(u, 1.3, 0.75, 0.09)
    b, twin = example.simulate(u, 0.75, 1.3, 0.09)
    np.testing.assert_allclose(twin, y, rtol=0, atol=1e-13)
    np.testing.assert_allclose(b, a + (1.3 - 0.75) * y, rtol=0, atol=1e-13)
    assert np.max(abs(b - a)) > 0.01
    _, shifted = example.simulate(u, 1.3, 0.75, 0.09, output_start=1.0)
    _, alternative = example.simulate(u, 0.75, 1.3, 0.09, output_start=1.0)
    t = np.arange(u.shape[1]) * 0.09
    expected = np.exp(-0.75 * t) - np.exp(-1.3 * t)
    np.testing.assert_allclose(
        shifted - alternative, np.tile(expected, (len(u), 1)), atol=1e-13, rtol=0
    )
    with pytest.raises(ValueError, match="finite"):
        example.simulate(u, 1.3, 0.75, 0)


def test_training_packet_has_no_extra_measurements(tmp_path):
    ids = example.generate(tmp_path)
    assert len(set(ids.values())) == 3
    assert example.generate(tmp_path) == ids
    t = inputs.load(tmp_path / ids["fit"], tmp_path / "request.json")
    assert not t.context.program.covered
    assert t.data.brief.keys == {"y1": "output", "u1": "drive"}
    assert all(set(r["targets"]) == {"output"} for r in t.data.rows)
    plans = json.loads((tmp_path / "schedules.json").read_text())
    jobs = forecast.validate(t.data.brief, ids["fit"], plans)
    assert list(jobs) == ["new", "reset"]
    assert jobs["new"]["inputs"] == jobs["reset"]["inputs"]
    assert jobs["reset"]["initial"] == {"output": 1.0}
    observed = []
    for label in ("fast", "slow"):
        c = channels.load(
            t.data, example.reading(False), tmp_path / ids[label], example.reading(True)
        )
        assert len(c.matches["relay"]) == 1 and len(set(c.events.groups)) == 5
        observed.append(c.observations["relay"])
    np.testing.assert_allclose(
        observed[1] - observed[0], 1.5 * c.reference["y1"], rtol=0, atol=1e-13
    )
    (tmp_path / "request.json").write_text("{}")
    with pytest.raises(ValueError, match="Modified"):
        example.generate(tmp_path)
