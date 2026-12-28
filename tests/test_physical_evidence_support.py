"""Exercise the nested study and its rendering without archived systems."""

import csv
import io

import numpy as np
import pytest

from scripts.physical_evidence import (
    bayes,
    nested_study,
    support,
    support_figure,
)
from scripts.physical_evidence.geometry import Panel, Policy, Space


def test_paired_experiments_use_identical_readings_and_stop_at_an_alias(monkeypatch):
    monkeypatch.setattr(nested_study, "DRAWS", 37)
    x = np.linspace(-1, 1, 24)
    original = Panel((Space.affine("proposed", x), Space.affine("other", x**2)))
    terms = ({"recovered": 2 * x + 1}, {"later": x**3})
    c = nested_study.questions(original, terms, list(range(len(x))))
    prior = bayes.centered_prior(np.array([x, x**2]), 0.0, 1.0)
    rule = Policy(0.1, 0.01, 0.95)
    args = c, prior, x, 0.01, rule, [77, 978], 9
    run = nested_study._fixed(*args)
    assert run == nested_study._fixed(*args)
    assert [r["pass"] for r in run["survival"]] == [37, 37, 0, 0]
    assert len(run["first"]) == 3
    assert run["first"][2]["reason"] == "unseparated_spaces:recovered"
    clean = [{"status": "examined"}] * len(c.groups)
    receipt = {
        "system": "X",
        "sensor": "channel",
        "simulation": run,
        "tracking": {"first_sufficient": 1},
        "original_count": 2,
        "clean": {"panel": clean, "grid": clean},
        "repeats": 1,
    }
    rows = list(csv.DictReader(io.StringIO(support._export([receipt]))))
    assert [r["first_draw_status"] for r in rows] == [
        "endorsed",
        "endorsed",
        "withheld",
        "stopped",
    ]
    assert rows[-1]["first_lower"] == ""
    run["survival"][-1]["interval"] = [0.1, 0.3]
    with pytest.raises(ValueError, match="bracket"):
        support._export([receipt])


def test_curves_use_the_same_events_and_pooled_error_as_the_grid():
    case = {
        "events": [
            {"name": "b", "sensor": [2, 3], "time": [0, 1], "best": [2, 3]},
            {"name": "a", "sensor": [1, 2], "time": [0, 1], "best": [1, 2]},
        ],
        "unit": 2,
    }
    design = {"lengths": [2, 2, 2], "events": ["a", "pilot", "b"]}
    derived = np.array([1, 4, 100, 100, 2, 3])
    b, a = support_figure.curves(case, design, derived, 0.5)
    assert b["rms"] == 0.0
    np.testing.assert_array_equal(a["residual"], [0.0, 1.0])
    with pytest.raises(ValueError, match="disagrees"):
        support_figure.curves(case, design, derived, 0.1)


def test_review_refuses_unverified_input_and_repeated_sections(tmp_path):
    (tmp_path / "FULL_REPORT.html").write_text("<html/>")
    with pytest.raises(ValueError, match="verified review"):
        support.build(tmp_path)
    with pytest.raises(ValueError, match="Unrecognized"):
        support._once("{{body}}{{body}}", "{{body}}", "data")


@pytest.mark.parametrize("gain", [-2.5, 0.0, 4.0])
def test_alias_bound_allows_both_calibration_orientations(gain):
    """An approximate public reconstruction limits how much can be excluded."""
    x = np.linspace(-2, 2, 29)
    z = x**2 - x
    rival = Space.affine("proxy", z + 0.02 * np.sin(5 * x))
    target = Space.affine("coordinate", z)
    # The residual is orthogonal to both the constant and the coordinate.
    noise = target.residual(np.sin(7 * x))
    observed = gain * z + 3 + noise
    excess = rival.distance(observed) - target.distance(observed)
    assert np.all(excess <= abs(gain) * rival.distance(z) + 1e-13)
