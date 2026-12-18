"""The instrumentation must leave every simulated transition untouched."""

import numpy as np
import pytest

from scripts import deg_events as events
from scripts import deg_simulation as sim


@pytest.mark.parametrize("setting", [sim.SHIFT, sim.FIXED, sim.NEUTRAL])
def test_same_draws_and_order(setting):
    census, flows = events.trace(setting, 859)
    np.testing.assert_array_equal(census, sim.simulate(setting, 859))
    assert flows.shape == (100, 2, 4)
    assert (flows >= 0).all()
    assert (flows[:, 0] >= flows[:, 1]).all()
    assert flows[:, 1, 0].sum() > 0


def test_resume_and_detect_changes(tmp_path, monkeypatch):
    job = tmp_path, 50, 1
    file = events.one(job)
    monkeypatch.setattr(events, "trace", lambda *a: pytest.fail("Recomputation"))
    assert file == events.one(job)
    file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Changed"):
        events.one(job)
    with pytest.raises(ValueError):
        events.run(tmp_path, 0)
