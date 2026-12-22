"""Exercise the evaluator with disjoint offline fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.open_expansion import search
from scripts.shape_arguments import assessment, packets, panel, policies


def _fixture(monkeypatch):
    law = panel.Law(39172, "ratio", 3, 0, True, 2, 1.83, 2.78, 0)
    monkeypatch.setattr(panel, "draw", lambda: (law,))
    info = packets.snapshot(0, positive.make("linear")["case"])
    return law, info


def test_diagnostic_symmetry_and_exact_names(monkeypatch):
    law, info = _fixture(monkeypatch)
    assert assessment.named(["atan(T)", "arctan(T)", "unreadable(T)"], "atan(T)") == 2
    assert assessment.named(["atan(2*T)", "X"], "atan(T)") == 0
    info["evidence"]["argument_order"] = ["v", "u"]
    rank = assessment.reference(law, info)
    assert rank["rank"] == 1
    assert rank["expected"] == "A*X/(1+B**2*Y**2)"
    info["box"]["slots"]["u"]["scale"] = 2
    with pytest.raises(ValueError):
        assessment.check_rows(0, info["box"])


def test_sealed_numerical_judgment(monkeypatch):
    _, row = _fixture(monkeypatch)
    train = search.Training.make(row)
    base = search.joint(train, [])
    row["fits"] = {
        "starting": base,
        "draws": {"0": dict.fromkeys(policies.POLICIES, base)},
    }
    row["draws"] = {"0": {"forms": ["sin(T)", "cos(T)", "atan(T)"]}}
    log = assessment._one(0, row)
    assert log["draws"]["0"]["named"] == 1
    scores = log["draws"]["0"]["scores"]
    assert scores["supplied"]["nmse"] < 1e-16
    assert scores["known_operation"]["nmse"] < 1e-16
    assert np.isfinite(scores["starting"]["events"]).all()
    assert log["simulator_max_delta"] < 1e-10
    assert len(scores["starting"]["events"]) == 24
