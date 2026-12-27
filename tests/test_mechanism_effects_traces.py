"""The perturbation at preparation leaves the declared initial value unchanged."""

import numpy as np

from scripts.mechanism_effects import system, traces, variations
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_process_evidence_coordinates import varying


def test_irregular_times_are_joined_to_the_right_event():
    b, rows, data = varying()
    law = Link("log", "level", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.8]))
    result = traces.summarize(s, variations.integrate(s, s.fine))
    assert result["sizes"] == [len(r["time"]) for r in rows]
    series = result["rows"][0]["series"]
    starts = [0, result["sizes"][0]]
    np.testing.assert_array_equal(np.array(series["via"])[starts], 0)
    np.testing.assert_allclose(
        np.array(series["direct"])[starts], -0.8 * s.left[1, s.reset]
    )
    assert len(series["free"]) == sum(result["sizes"])
