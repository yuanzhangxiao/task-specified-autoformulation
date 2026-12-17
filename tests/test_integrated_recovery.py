"""Continuation uses its own budget and retains the original decision on failure."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import integrated_recovery as recovery
from tests.test_candidate_fitting import _case


def _blocked(*args, **kwargs):
    pytest.fail("Unexpected retry")


def test_resume_two_distinct_lineages_on_one_finer_grid_and_count_calls():
    packet = _case()
    original = recovery.fitting.fit_candidate(*packet, calls_per_start=6)
    saved = deepcopy(original)
    assert original["decision"]["action"] == "continue_fit"
    out = recovery.retry(*packet, original, calls_per_start=90)
    assert original == saved
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert out["status"] == "recovered"
    fit = out["result"]
    assert fit["decision"]["action"] == "retain" and fit["numerical_agreement"]
    assert fit["nmse"] < 1e-12 and fit["input_sha256"] == original["input_sha256"]
    assert fit["fit"]["rk4_substeps"] == 4
    assert fit["starts"] == [
        a["parameters"] for a in original["attempts"] if a["stage"] == "pooled"
    ]
    assert fit["starts"][0] != fit["starts"][1]
    assert all(p["c"] == 0.4 for p in fit["starts"])
    assert out["search_calls"] == fit["search_calls"] <= 180
    assert out["information_calls"] == fit["information"]["calls"] > 0
    assert recovery.retry(*packet, fit)["reason"] == "already_retried"


def test_skip_valid_fit_and_reject_changed_input_before_retry(monkeypatch):
    c, s, rows = _case()
    fit = recovery.fitting.fit_candidate(c, s, rows, calls_per_start=90)
    monkeypatch.setattr(recovery.fitting, "_fit_candidate", _blocked)
    check = recovery.retry(c, s, rows, fit)
    assert check["status"] == "skipped" and check["search_calls"] == 0
    for limit in (5, True, 6.5):
        with pytest.raises(ValueError, match="six"):
            recovery.retry(c, s, rows, fit, calls_per_start=limit)
    rows[-1]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="training fold"):
        recovery.retry(c, s, rows, fit)


def test_failed_retry_is_counted_and_cannot_be_retried_again(monkeypatch):
    packet = _case()
    original = recovery.fitting.fit_candidate(*packet, calls_per_start=6)
    out = recovery.retry(*packet, original)
    assert out["status"] == "declined" and out["result"] is None
    assert out["reason"] == "numerically_unresolved"
    assert 0 < out["search_calls"] <= 12
    monkeypatch.setattr(recovery.fitting, "_fit_candidate", _blocked)
    assert recovery.retry(*packet, out["declined_result"])["status"] == "skipped"


def test_no_terminal_confirmation_by_cloning_an_incumbent():
    packet = _case()
    original = recovery.fitting.fit_candidate(*packet, calls_per_start=6)
    a, b = (a for a in original["attempts"] if a["stage"] == "pooled")
    a["parameters"] = b["parameters"]
    assert recovery._starts(original)[1] == original["starts"]
    a["parameters"] = None
    assert recovery._starts(original)[1][0] == original["starts"][0]
    b["parameters"]["c"] = 99
    with pytest.raises(ValueError, match="continuation starts"):
        recovery.retry(*packet, original)


def test_interior_margin_only_in_solver_and_recovered_fit_still_for_review(
    monkeypatch,
):
    c, s, rows = _case()
    s["formula"]["equations"]["y"] += "-a*y*0.05"
    s["graph"]["sources"]["y"].append("y")
    rows[-1]["targets"]["y"] = [3, 4.5, 6.5, 8]
    original = recovery.fitting.fit_candidate(c, s, rows, calls_per_start=6)
    model = recovery.fit_protection.ProtectedSearch
    caps = []

    class Traced(model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.before = self.caps.copy()

        def run(self, p):
            caps.append((self.before, self.caps))
            return super().run(p)

    monkeypatch.setattr(recovery.fit_protection, "ProtectedSearch", Traced)
    out = recovery.retry(c, s, rows, original, calls_per_start=150)
    assert out["status"] == "recovered"
    fit = out["result"]
    assert fit["decision"]["action"] == "review_input"
    assert len(caps) == 2
    for before, after in caps:
        assert np.all(after <= before) and np.any(after < before)
    for a in fit["attempts"][2:]:
        assert a["comparison"]["reserve_sd"] > 0
        assert a["steps"] == 8 and a["violations"] == []
    assert out["search_calls"] == sum(a["calls"] for a in fit["attempts"])
    assert out["search_calls"] <= 300


def test_gate_regression_against_original_overrides_two_start_agreement(monkeypatch):
    packet = _case()
    original = recovery.fitting.fit_candidate(*packet, calls_per_start=6)
    monkeypatch.setattr(recovery.fit_protection, "violations", lambda *_: ["train_0/y"])
    out = recovery.retry(*packet, original, calls_per_start=90)
    assert out["status"] == "declined" and out["result"] is None
    assert out["reason"] == "incumbent_protection_failed"
    assert out["violations"] == ["train_0/y"]
    assert out["declined_result"]["numerical_agreement"]
