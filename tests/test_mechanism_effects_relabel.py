"""Hidden coordinates may change the fitted coefficients in a printout."""

from dataclasses import replace

import numpy as np

from scripts.mechanism_effects import relabel, system
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_feedback_trajectory_transforms_every_start():
    s = linear([0.3, -0.1], [2.0, 1.0], [0.2, 0.0], [[-1, 0], [2, -3]])
    s = replace(s, start=np.array([[0.3], [1.0], [2.0]]))
    assert relabel.check(s, 8)["agrees"]
    assert not np.allclose(s.start, relabel.reparameterize(s).start)


def test_preparation_ports_and_observation_transform(monkeypatch):
    b, _, data = varying()
    law = Link("odds", "ratio", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.6, 0.3, 0.2, 0.1]))
    assert relabel.check(s, 8)["agrees"]
    monkeypatch.setattr(
        relabel, "reparameterize", lambda q: replace(q, observation=q.observation + 0.1)
    )
    assert not relabel.check(s, 8)["agrees"]
