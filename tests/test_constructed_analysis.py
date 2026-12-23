"""Checks on evaluator arithmetic and on the separation of construction and truth."""

import ast
from pathlib import Path

import numpy as np
import pytest

from scripts.constructed_assessment import (
    analysis,
    audit,
    compression,
    information,
    task,
    trial,
)
from scripts.ordered_assessment import geometry
from tests.test_constructed_task import packet


def test_custodian_modules_cannot_inform_fitting_or_ranks():
    base = Path(task.__file__).resolve().parent
    for name in (
        "trial",
        "task",
        "models",
        "contrasts",
        "review",
        "study",
        "construction",
        "__main__",
    ):
        module = ast.parse((base / (name + ".py")).read_text())
        for n in ast.walk(module):
            if isinstance(n, (ast.ImportFrom, ast.Import)):
                imported = [a.name for a in n.names] + [
                    getattr(n, "module", None) or ""
                ]
                assert not any(
                    "orion" in s
                    or s in {"audit", "statistics", "information", "analysis"}
                    for s in imported
                )


def test_nominal_and_empty_power_limits():
    x = np.array([[[0, 0, 0]], [[0, 1, 0]]], float)
    g = geometry.build(x, 0)
    out = information.ceilings(np.zeros(4), g, 0.025)
    assert out["power"] == out["history_power"] == pytest.approx(0.025)
    out = information.ceilings(np.array([3, 0, 0, 0.0]), g, 0.025)
    assert out["x"] == pytest.approx(3 / np.sqrt(2))
    assert out["history_power"] == pytest.approx(0.025)
    x[:, :, 2] = x[:, :, 1]
    g = geometry.build(x, 0)
    out = information.ceilings(np.ones(4), g, 0.025)
    assert out["history_power"] == 0
    with pytest.raises(ValueError):
        information.ceilings(np.ones(3), g, 0.025)
    info = {"a": out}
    data = information.limits(
        [{"id": "a", "label": "H", "decisions": {"graph": 1}}], info, "graph"
    )
    assert data["history_power"]["no_comparison"]["n"] == 1


def test_strict_tolerance_never_changes_raw_prior_or_scores():
    val = 1 + 96 * np.finfo(float).eps
    m = {
        "g": {
            "a": {"prob": [float(val), 0.0, 0.0], "keep": list("NCH"), "reason": "..."}
        }
    }
    exception = {
        "validation_copy_upper_tolerance": 128 * np.finfo(float).eps,
        "scores_use_original_bytes": True,
        "excess_by_arm_and_id": {"g": {"a": val - 1}},
    }
    audit.verify_votes(m, ["g"], {"a": None}, exception)
    assert m["g"]["a"]["prob"][0] == val
    with pytest.raises(ValueError):
        audit.verify_votes(
            m, ["g"], {"a": None}, exception | {"excess_by_arm_and_id": {}}
        )
    m["g"]["a"]["prob"][0] = 1.0000000001
    with pytest.raises(ValueError):
        audit.verify_votes(m, ["g"], {"a": None}, exception)


def test_retention_tail_and_loss_limit():
    # Omitted after 1 in C and H: 2/10 and 1/10, respectively.
    w = {"C": np.log([4.0, 2.0]).tolist(), "H": np.log([3.0, 1.0]).tolist()}
    check = compression.retained(w, 0.1)
    assert check["one"]["omitted"] == pytest.approx(0.3)
    assert check["one"]["bound"] == pytest.approx(0.9 * 0.4 + 0.3 * 0.15)
    assert check["three"]["bound"] == 0
    assert check["needed"]["0.05"] == 2
    z = compression.retained({"C": [1000.0], "H": []}, 0.2)
    assert z["one"]["bound"] == 0
    for p in ({"C": [], "H": []}, {"C": [0, 1], "H": []}, {"C": [np.nan], "H": []}):
        with pytest.raises(ValueError):
            compression.retained(p, 0.1)


def test_replay_scores_exactly_without_any_assessment_measurements():
    raw = packet()
    cfg = task.settings() | {"size": 40}
    rec = trial.issue(task.prepare(raw, cfg), cfg).record
    assert compression.audit(raw, rec, cfg)["status"] == "checked"
    assert analysis.cost({"a": rec}, "graph")["kept"] == 9
    rec["menus"]["graph"][2]["detail"]["terms"] = [["made_up"]]
    with pytest.raises(ValueError, match="ordering"):
        compression.audit(raw, rec, cfg)


def test_calibration_counts_only_issued_probabilities():
    a = {"prob": [0.0, 1.0, 0.0], "keep": ["H"]}
    rows = [
        {"label": "H", "submission": {"g": a}},
        {"label": "C", "submission": {"g": a | {"prob": None}}},
    ]
    assert analysis.calibration(rows, "g", 0.95) == {
        "issued": 1,
        "high": 1,
        "outside": 1,
        "wrong": 1,
        "confusions": {"H_C": 1},
    }
