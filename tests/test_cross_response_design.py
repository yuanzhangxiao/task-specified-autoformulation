"""No case name, expected sign or control-event identity reaches the search."""

import numpy as np
import pytest

from scripts.cross_response import audit, design, measure, parents
from tests.test_cross_response_projection import analyse, controls


def test_prediction_noise_is_not_an_explanatory_direction():
    a = np.ones(7)
    b = np.column_stack((a, a * 1e-12))
    val, rank = design._distance(b, np.array([1.0]))
    assert rank == 0 and val == 7
    assert design._distance(b, np.array([1e-10]))[0] < 1e-20


def test_nested_additions_and_units():
    reports = []
    for name, scale, time in (("red", 1, 1), ("blue", 10, 60)):
        model, rows = controls(scale, name, time)
        ref, curves = analyse(model, rows)
        p = measure.priorities(ref)[0]
        baseline = design.screen(model, rows, curves, ref, p)
        assert baseline["response"] < 1e-18 and baseline["levels"] < 1e-18
        menu = design.nominations(model, rows, ref, curves, p)
        assert len(menu["order"]["levels"]) == len(menu["order"]["response"]) == 4
        assert design.start(model, rows, p, menu, "coefficients", 0) == model
        _ = design.start(model, rows, p, menu, "levels", 2)
        reports.append(
            [
                (driver, form, t / time if t else t)
                for driver, form, t in design.menu(model, rows, p)
            ]
        )
    assert reports[0] == reports[1]


def test_reject_wrong_complement_and_wrong_semantics(tmp_path, monkeypatch):
    text = "A public example"
    monkeypatch.setattr(parents.release, "packet", lambda folder: (text, controls()[1]))
    with pytest.raises(ValueError, match="complement"):
        parents.complement(tmp_path, {"public": "wrong", "omit": []})
    with pytest.raises(ValueError, match="receipt"):
        parents.check({"artifact_sha256": "wrong"}, "test", "semantics")
    with pytest.raises(ValueError):
        parents.manifest([])


def test_invalid_trial_is_not_eligible():
    m, rows = controls()
    report = audit.assess(m | {"id": "wrong"}, rows, m, {}, {})
    assert not report["eligible"] and not report["protected"]
