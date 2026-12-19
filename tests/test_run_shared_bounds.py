"""Controlled case with a specification that requires an interaction."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit

from scripts import run_shared_bounds as study
from tests.test_shared_response_bound import _pair


def competition():
    _, rows = _pair()
    graph = {
        "variable_types": {"y": "algebraic"},
        "initializers": {},
        "sources": {"y": ["u", "v"]},
    }
    formula = {
        "equations": {"y": "a*tanh(u)+b*v"},
        "initializers": {},
        "parameters": {"a": 0.0, "b": 0.0},
    }
    base = {"spec": {"graph": graph, "formula": formula}, "before": 0.0}
    interaction = deepcopy(base)
    interaction["spec"]["formula"]["equations"]["y"] += "+c*u*v"
    interaction["spec"]["formula"]["parameters"]["c"] = 1.0
    item = {"rows": rows[:3], "scales": {"y": 1.0}, "variants": [base, interaction]}
    labels = [False, False, True, True]
    pred = {
        "rows": [{"truth": [b], "calls": 1} for b in labels],
        "predictions": [[[[float(b)]] * 4] for b in labels],
        "targets": ["y"],
        "scales": item["scales"],
        "claims": ["interaction"],
    }
    return item, rows[3:], pred


def test_only_linked_proof_can_save_the_additive_recovery(monkeypatch):
    monkeypatch.setattr(study.evidence, "GRID", [(0.25, 0.0, "pattern")])
    a, b, pred = competition()
    limits = study._limits(a, b)
    first, second = limits[0]["bounds"]
    assert first["signed"] == 0
    assert 47.99 < first["linked"] <= 48
    assert second["linked"] == 0
    result = study._compare(pred, b, limits)
    assert result["common"] == {
        "previous": [],
        "projected": [],
        "signed": [],
        "linked": [0],
    }
    for case in result["scenarios"]:
        check = case["linked"]
        assert check["p_full"][0] == pytest.approx(expit(24))
        assert check["largest_error"] <= check["bound"] < 1e-9
    # If the family could freely sacrifice fit quality, retain the competitor.
    a["variants"][0]["before"] = 1.0
    assert study._limits(a, b)[0]["bounds"][0]["linked"] == 0


def test_assessment_cannot_be_reused_as_fit_or_bypass_exhaustive_check():
    a, b, pred = competition()
    with pytest.raises(ValueError, match="train"):
        study._limits(a, a["rows"][:1])
    limits = study._limits(a, b)
    limits[0]["bounds"][0]["linked"] = 1e8
    with pytest.raises(ValueError, match=r"ceiling|upper"):
        study._compare(pred, b, limits)
    with pytest.raises(ValueError):
        study._pad(np.nan)


def test_exact_opposite_label_forecasts_are_a_separate_diagnostic():
    _, _, pred = competition()
    assert not study.indistinguishable(pred)[0]["slots"]
    pred["predictions"][2] = [[[1.0], [0.0], [-0.0], [0.0]]]
    assert study.indistinguishable(pred)[0] == {
        "slots": 3,
        "classes": 1,
        "example": [0, 2],
    }
    pred["predictions"][2][0][1][0] = 1e-16
    assert not study.indistinguishable(pred)[0]["slots"]
