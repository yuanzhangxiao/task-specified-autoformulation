"""Range estimates must distinguish mixed schedules from in-schedule changes."""

import numpy as np
import pytest

from scripts.mechanism_effects import measure, system, variations
from scripts.process_evidence import optimize
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_crossovers_and_weak_numerical_results():
    for sample, expected in [([1, 2, -1, -1], 0), ([1, -2, 1, -1], 2)]:
        a = np.array([*sample, 0, 0], dtype=float)
        r = measure.summary(a, a, [2, 2])
        assert r["direction"] == "mixed"
        assert r["event_counts"]["mixed"] == expected
        assert measure.summary(-a, a, [2, 2])["direction"] == "unresolved"
        assert measure.summary(a * 1e-12, a * 1e-12, [2, 2])["direction"] == "quiet"
        with pytest.raises(ValueError):
            measure.summary(a, a, [2, 3])


def test_local_and_history_gains_on_a_delayed_path():
    s = linear([0, 1], [0, -1], [1, 0], [[-1, 0], [1, -1]])
    pair = measure.Pair(
        variations.integrate(s, 4), variations.integrate(s, 8), 1.0, 8, 1e-7
    )
    a, b = measure.report(s, pair, None)["pairs"]
    assert a["measurements"]["via"]["direction"] == "negative"
    assert "free" not in a["measurements"]
    assert b["certificate"]["kernel"]["order"] == 1
    assert b["measurements"]["local"]["direction"] == "quiet"
    assert b["measurements"]["via"]["direction"] == "positive"
    assert b["measurements"]["free"]["direction"] == "positive"
    with pytest.raises(ArithmeticError):
        measure._match("nonpositive", b["measurements"]["via"])


def test_algebraic_tip_never_uses_a_rate_check():
    b, _, data = varying()
    law = Link("log", "level", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.8]))
    seed = variations.integrate(s, s.fine)
    expected = optimize.score(data, seed.predictions, [])[0]
    pair = measure.checked(s, data, expected)
    info = measure.report(s, pair, None)
    assert info["endpoint"] == "level" and info["starts"] == 2
    assert info["pairs"][0]["measurements"]["alignment"]["direction"] == "negative"
    with pytest.raises(ValueError, match="Training loss"):
        measure.checked(s, data, -1.0)
