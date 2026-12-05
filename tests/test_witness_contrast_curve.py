"""Regression checks for the fitting-only post hoc contrast certificates."""

import hashlib
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from autoformalism.benchmarks.audited_release import seal
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.witness_term_nomination import nominate_terms
from scripts import audit_witness_contrast_curve as audit


def rectangle():
    return [
        {
            "id": f"train_{i}",
            "time": [0, 1, 2],
            "targets": {"y": [10, 10 + a * b, 10 - 2 * a * b]},
            "supplied": {"a": [0, a, 0], "b": [0, b, 0]},
        }
        for i, (a, b) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1)))
    ]


def test_free_gain_two_timestamps_matches_independent_lp():
    rng = np.random.default_rng(134)
    v = rng.normal(size=12)
    v[0] = 0
    y = rng.normal(size=12)
    t = np.arange(len(v))
    out = audit.fixed_rate_floor(t, y, v, 3)
    A = np.column_stack((np.r_[v, -v], -np.ones(2 * len(v))))
    opt = linprog(
        [0.0, 1.0], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None), (0, None)]
    )
    assert opt.success
    assert out["contrast_error_floor"] == pytest.approx(opt.x[1])
    assert out["replayed_max_error"] == pytest.approx(opt.x[1])
    first, last = out["support"]
    a, b = first["unit_response"], last["unit_response"]
    proved = abs(b * first["contrast"] - a * last["contrast"]) / (abs(a) + abs(b))
    assert proved == pytest.approx(opt.x[1])
    zero = audit.fixed_rate_floor(t, y, np.zeros_like(v), 3)
    assert zero["contrast_error_floor"] == max(abs(y))
    with pytest.raises(ValueError, match="aligned finite"):
        audit.fixed_rate_floor(t, y, np.full_like(v, np.nan), 3)


def test_sign_floor_covers_sum_and_exact_zero_profiles():
    rows = rectangle()
    nomination = nominate_terms(rows, "y", ["a", "b"])
    terms = [r["term"] for r in nomination["candidates"]]
    (witness,) = nomination["witnesses"]
    result = audit.witness_audit({r["id"]: r for r in rows}, "y", terms, witness, 0.0)
    assert result["one_common_forcing_profile"]
    assert result["nonzero_forcing_profile_classes"] == 1
    assert result["all_terms_any_rate_per_observation_floor"] == 0.25
    assert result["all_terms_any_rate_contrast_floor_exact"] == "1"
    squares = [p for p in result["products"] if len(set(p["term"]["inputs"])) == 1]
    assert len(squares) == 2
    assert all(p["fixed_rate"]["contrast_error_floor"] == 2 for p in squares)


def test_mixed_sign_interior_fails_certificate():
    # Under (1,-1,-1,1) weighting the two endpoints have positive forcing
    # but p(s)=(s-1/4)(s-3/4) is negative between them.
    rows = rectangle()
    for row, (a, b) in zip(rows, ((0, 0), (1, 0), (0, 1), (1, 1)), strict=True):
        row["supplied"]["a"] = [0.0, -0.25 * a, 0.75 * a]
        row["supplied"]["b"] = [0.0, -0.75 * b, 0.25 * b]
    nomination = nominate_terms(rows, "y", ["a", "b"])
    (witness,) = nomination["witnesses"]
    result = audit.witness_audit(
        {r["id"]: r for r in rows}, "y", nomination["nominated"], witness, -1.0
    )
    (product,) = result["products"]
    lo, hi = map(Fraction, product["bernstein_range_exact"])
    assert lo < 0 < hi
    assert not product["uniform_sign_certified"]
    assert result["all_terms_any_rate_per_observation_floor"] is None


def test_audit_reads_only_group_observations_and_rechecks_seals(tmp_path):
    root = tmp_path / "experiment"
    public = tmp_path / "public"
    rows = rectangle()
    entries = [
        {
            "trajectory_id": r["id"],
            "targets": r["targets"],
            "auxiliaries": {},
            "external_inputs": r["supplied"],
            "time": r["time"],
        }
        for r in rows
    ]
    # Untouched, deliberately unusable trajectory from another fitting rotation.
    entries.append({"trajectory_id": "train_ignored"})
    seal(public / "train.json", {"name": "train", "rows": entries})
    source = public / "train.json"
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "witness-nonlinear-1",
            "structure": {"target": "y"},
            "public_inputs": {
                "train.json": hashlib.sha256(source.read_bytes()).hexdigest()
            },
        },
    )
    group = {
        "events": [r["id"] for r in rows],
        "nomination": nominate_terms(rows, "y", ["a", "b"]),
    }
    sealed_write(
        root / "even" / "fitting.json",
        {"plan": plan["artifact_sha256"], "group": group},
    )
    result = audit.audit(root, public, "even", -0.6)
    assert result["fitting_events"] == group["events"]
    assert len(result["witnesses"][0]["products"]) == 3
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs"):
        audit.audit(root, public, "even", -0.6)
