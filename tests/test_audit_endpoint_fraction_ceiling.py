"""Exact dual proofs for maxima and infeasible tabulated endpoint problems."""

from fractions import Fraction

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import audit_endpoint_fraction_ceiling as audit


def test_rational_bound_and_tamper_detection():
    matrix = np.array([[2.0, 1.0], [-1.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
    rhs = np.array([3.0, 1.0, 10.0, 10.0])
    r = audit.certificate(matrix, rhs, ["change", "contrast", "minimum", "maximum"])
    assert Fraction(r["dual_sum_exact"]) == Fraction(5, 3)
    assert audit.verify_certificate(matrix, rhs, r)
    assert not audit.verify_certificate(matrix, rhs, r | {"upper_fraction": 1.5})
    assert not audit.verify_certificate(matrix, rhs + 1, r)
    # Repair a deliberately rounded approximate dual, using the two-sided x rows.
    weights = np.array([0.3333, 0.6667, 0.0, 0.0])
    upper, proof = audit._complete(matrix, rhs, [0, 1], weights)
    assert Fraction(5, 3) <= upper < Fraction(5, 3) + Fraction(1, 100)
    assert all(Fraction(w) > 0 for _, w in proof)


def test_farkas_ray_and_inconclusive_numerical_status(monkeypatch):
    a = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 1.0]])
    b = np.array([0.0, -1.0, 0.0])
    r = audit.certificate(a, b, ["end_high", "end_low", "signed"])
    assert r["status"] == "certified_infeasible" and Fraction(r["dual_sum_exact"]) < 0
    assert audit.verify_certificate(a, b, r)
    monkeypatch.setattr(audit, "_proposal", lambda *_, **kw: (2, None))
    assert audit.certificate(a, b, ["a", "b", "c"])["status"] == "unresolved"


def test_unbounded_free_fraction_cannot_produce_upper():
    m = np.array([[1.0, 0.0], [-1.0, 0.0]])
    out = audit.certificate(m, np.array([1.0, 1.0]), ["a", "b"])
    assert out["status"] == "unresolved" and out["upper_fraction"] is None


def test_exclusionaudit_waives_signed_limit_at_zero_and_checks_fit_and_provenance(
    tmp_path,
):
    root = tmp_path / "bounds"
    plan = sealed_write(
        root / "plan.json", {"source": "same", "fitting_events": ["train_0"]}
    )
    source = {
        "term_index": 0,
        "rate_index": 0,
        "result": {"status": "certified_upper", "upper_fraction": -0.1},
    }
    sealed_write(
        root / "summary.json", {"plan": plan["artifact_sha256"], "rows": [source]}
    )
    outcomes = {
        "00/000/0-1": {"fit_nmse": 0.01, "status": "conditional_optimum"},
        "00/000/1-4": {"status": "unresolved"},
    }

    def matched(name, src, records):
        path = tmp_path / name
        roster = sealed_write(
            path / "roster.json",
            {"events": ["train_0"], "source_fitting": src, "live": list(records)},
        )
        sealed_write(
            path / "search.json",
            {"roster": roster["artifact_sha256"], "arms": {"constrained": records}},
        )
        return path

    r = audit.audit_live_cells(root, matched("valid", "same", outcomes))
    assert r["excluded_ids"] == ["00/000/1-4"]
    with pytest.raises(ValueError, match="verified fit"):
        audit.audit_live_cells(
            root,
            matched(
                "disqualifies",
                "same",
                outcomes
                | {"00/000/1-4": {"status": "conditional_optimum", "fit_nmse": 0.07}},
            ),
        )
    with pytest.raises(ValueError, match="provenance"):
        audit.audit_live_cells(root, matched("foreign", "different", outcomes))
