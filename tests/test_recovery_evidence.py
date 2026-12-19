"""Training evidence, posterior uncertainty, and fitting controls."""

import json

import numpy as np
import pytest

from scripts import recovery_census as census
from scripts import recovery_evidence as evidence


def test_missing_forecasts_keep_possible_probability():
    truth = np.array([[1], [1], [0], [0]], bool)
    a = np.array([0, 1, 0, 1], bool)
    ll = np.array([[-4.0, -7.0], [-4.0, -7.0], [-0.5, -0.5], [-0.5, -0.5]])
    p = evidence._sensitivity(
        ll, truth, evidence._prior(truth, "pattern"), np.ones(4, bool), a, a, 4
    )
    assert p["all"][0] < 0.001
    assert p["unsettled_bounds"][0][1] > 0.7
    assert p["unsettled_bounds"][0][0] < p["all"][0]
    assert p["excluded"] == [True, True]
    assert p["excluded_with_unsettled"] == [False, False]
    assert p["required_refits"] == 2
    assert p["extra_mass_limit"][0] < 0.05
    assert p["actual_tv"] <= p["scan_bound"] + 1e-12
    unknown = evidence._sensitivity(
        ll, truth, evidence._prior(truth, "pattern"), np.ones(4, bool), a, a & False, 4
    )
    assert unknown["unsettled_bounds"][0] == pytest.approx([p["all"][0]] * 2)


def test_same_input_no_data_and_distinct_expansion():
    def series(x):
        return [[0.0], [float(x)], [float(x)]]

    predictions = [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 0.0, 0.0]
    r = {
        "rows": [
            {
                "truth": [i % 4 < 2],
                "origin": ["previous" if i < 4 else "other"],
                "after": bool(i % 2),
                "status": "refit",
                "calls": int(i % 2),
            }
            for i in range(8)
        ],
        "targets": ["z"],
        "scales": {"z": 2.0},
        "predictions": [[series(x)] for x in predictions],
    }
    rows = [
        {
            "trajectory_id": "train_1",
            "time": [0.0, 1.0, 2.0],
            "targets": {"z": [99.0, 3.0, 3.0]},
        }
    ]
    result = evidence.assess(r, rows)
    assert result["path"][0]["action"] == "expand family"
    assert result["floors"]["start"][0] == {"yes": 1.0, "no": 1.0}
    assert result["floors"]["all"][0] == {"yes": 0.0, "no": 1.0}
    assert result["grid"][0]["start"][0] == pytest.approx(0.5)
    assert len(result["grid"]) == 12
    assert result["calls"] == 4
    json.dumps(result, allow_nan=False)
    r["rows"][0]["after"] = True
    with pytest.raises(ValueError, match="paired"):
        evidence.assess(r, rows)


def test_zero_gain_changes_claim_after_fit():
    pytest.importorskip("casadi")
    from tests.test_joint_mechanisms import _model

    model = _model()
    spec = model["spec"]
    spec["formula"]["parameters"].update(a=0.0, b=0.0)
    assert census.relabel(
        spec, [{"kind": "input", "source": "u", "target": ""}], ["y"]
    ) == [False]


def test_worker_never_calls_optimizer_on_omitted_data(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_write

    label = "anonymous/fold-1"
    case = {
        "roots": [
            {"names": ["previous"], "model": {"contract": {}, "artifact_sha256": "id"}}
        ],
        "inputs": {"events": ["train_a"], "omitted": ["train_b"]},
    }
    sealed_write(tmp_path / label / "coverage.json", {"screen": {}})
    monkeypatch.setattr(
        census.matched_locks, "_input", lambda *_: ({}, [{"trajectory_id": "train_b"}])
    )
    with pytest.raises(ValueError, match="Fitting data"):
        census._worker((tmp_path, tmp_path / "new", label, 0, case, 1, "key"))


def test_no_promotion_if_recovery_can_reverse_exclusion():
    g = {
        "start": [0.3, 0.3],
        "with_refits": [0.2, 0.2],
        "all": [0.01, 0.01],
        "unsettled_bounds": [[0.001, 0.60], [0.003, 0.04]],
        "scale_warning": True,
        "excluded": [True, True],
        "excluded_with_unsettled": [False, False],
    }
    a, b = evidence.audit(
        {
            "status": "assessed",
            "grid": [g],
            "claims": [{}],
            "floors": {"all": [{"yes": 1, "no": 1}] * 2},
        }
    )
    assert a["point_review"] and not a["review_with_unsettled"]
    assert "check discrepancy law" in a["flags"] and a["outside_limit"] is None
    assert b["outside_limit"] == pytest.approx(0.01 / 0.96)


def test_resume_or_fail_closed(tmp_path, monkeypatch):
    from scripts import run_recovery_evidence as study

    monkeypatch.setattr(study.coverage_controls, "simulate", dict)
    first = study.run(tmp_path)
    assert study.run(tmp_path) == first
    with pytest.raises(ValueError, match="sources"):
        study.run(tmp_path, source=tmp_path)
    monkeypatch.setattr(evidence, "GRID", [])
    with pytest.raises(ValueError, match="frozen artifact"):
        study.run(tmp_path)


def test_offline_report_escapes_and_checks_identity(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts import continuous_search_control, coverage_controls
    from scripts.report_recovery_evidence import render

    plan = sealed_write(tmp_path / "plan.json", {"test": True})
    compare = tmp_path / "rates"
    extra = sealed_write(compare / "plan.json", {"control": True})
    sealed_write(
        compare / "results.json",
        {
            "plan": extra["artifact_sha256"],
            "rows": continuous_search_control.experiment(4, 8),
        },
    )
    sealed_write(
        tmp_path / "results.json",
        {
            "plan": plan["artifact_sha256"],
            "controls": coverage_controls.simulate(10),
            "folds": {"<x>": {"status": "no selected fit", "reason": "<other>"}},
        },
    )
    html = render(tmp_path, compare).read_text()
    assert "data:image/png;base64" in html
    assert "&lt;other&gt;" in html and "<other>" not in html
    bad = tmp_path / "other"
    sealed_write(bad / "plan.json", {"unexpected": True})
    sealed_write(bad / "results.json", {"plan": plan["artifact_sha256"]})
    with pytest.raises(ValueError, match="Inconsistent"):
        render(tmp_path, bad)
