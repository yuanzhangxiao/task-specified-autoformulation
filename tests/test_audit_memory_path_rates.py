"""Verified bounds and fitting-only replay for the retrospective rate audit."""

import hashlib
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_memory_path_rates as audit
from tests.test_witness_contrast_curve import rectangle


def test_three_knot_bound_remains_valid_without_a_verified_optimum():
    c = SimpleNamespace(observed=np.array([0.0, -1.0, 2.0, 0.0]), extrema=(1, 2))
    x = np.array([[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [5.0, 10.0]])
    result = audit.three_point_bounds(c, x)
    assert result["half_amplitude"]["lower_bound"] == 12.5
    for g in ([0.5, 1.0], [1.0, 1.0], [0.5, 2.0]):
        achieved = max(abs(x @ g - c.observed))
        assert all(v["lower_bound"] <= achieved for v in result.values())
    assert result["free"]["lower_bound"] == pytest.approx(25 / 16)


def test_audit_reuses_verified_joint_problem_and_resumes(tmp_path, monkeypatch):
    root, public, out = (tmp_path / s for s in ["fit", "public", "audit"])
    rows = rectangle()
    ids = [r["id"] for r in rows]
    raw = [
        {
            "trajectory_id": r["id"],
            "time": r["time"],
            "targets": r["targets"],
            "auxiliaries": {},
            "external_inputs": r["supplied"],
        }
        for r in rows
    ]
    raw.append({"trajectory_id": "train_outside_group"})
    seal(public / "train.json", {"name": "train", "rows": raw})

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    sources = {
        Path(m.__file__).name: digest(Path(m.__file__))
        for m in (audit.solver, audit.nomination, audit.capacity)
    }
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "witness-memory-paths-1",
            "code": sources,
            "guided_fraction": 0.5,
            "public_train_sha256": digest(public / "train.json"),
        },
    )
    proposal = audit.nomination.nominate_terms(rows, "y", ["a", "b"])
    w = proposal["witnesses"][0]
    term = proposal["nominated"][0]
    fam = {
        route + "_1": {"term": term, "indices": [1, 0], "route": route}
        for route in ("both", "guided")
    }
    menus = {v["route"]: [f"{k}/001", f"{k}/000"] for k, v in fam.items()}
    g = {
        "events": ids,
        "scale": float(np.std([r["targets"]["y"] for r in rows])),
        "rates": [[-1.0, 0.7], [-1.0, 1.0]],
        "families": fam,
        "nomination": proposal,
        "witnesses": [w],
        "triggers": [{"weights": w["weights"], "one_common_forcing_profile": True}],
    }
    sealed_write(
        root / "even" / "fitting.json",
        {"plan": plan["artifact_sha256"], "group": g, "menus": menus},
    )
    outdata = audit.experiment(root, public, out)
    (result,) = outdata["witnesses"]
    assert result["indices"] == [1, 0]
    assert result["weight_l1"] == 4
    for ix in (0, 1):
        expected = audit.capacity.capacity_audit(rows, "y", term, w, *g["rates"][ix])
        cell = sealed_read(out / "witness-00" / "rates" / f"{ix:03}.json")["result"][
            "profiles"
        ]
        for mode in ("free", "half_amplitude"):
            ref = (
                expected["paths"]["joint"]
                if mode == "free"
                else expected["guided_joint"]
            )
            assert all(cell[mode][k] == v for k, v in ref.items())
            if ref["status"] == "verified":
                assert (
                    0
                    <= cell[mode]["fitting_nmse_floor"]
                    <= ref["dual_lower_bound"] ** 2 / result["nmse_denominator"]
                )

    def forbidden(*args):
        pytest.fail("Expected cached per-rate evidence during resume")

    monkeypatch.setattr(audit, "_cell", forbidden)
    assert audit.experiment(root, public, out) == outdata
    with pytest.raises(ValueError, match="indices differ"):
        audit.shared_slots(g, menus | {"both": []}, term)
    path = public / "train.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Incompatible rate"):
        audit.experiment(root, public, out)


def test_missing_guided_solution_preserves_free_rate_bound(monkeypatch):
    events = rectangle()
    proposal = audit.nomination.nominate_terms(events, "y", ["a", "b"])
    w = proposal["witnesses"][0]
    c = audit.capacity.prepare_contrast(events, "y", w)
    profile = audit.capacity._profile

    def fail_guided(c, x, *, guided):
        if guided:
            raise ArithmeticError("simulated inability to verify dual solution")
        return profile(c, x)

    monkeypatch.setattr(audit.capacity, "_profile", fail_guided)
    poly = audit._polynomial(c, proposal["nominated"][0], w)
    out = audit._cell(c, poly, 0.0, 1.0, Fraction(8))
    assert out["profiles"]["free"]["status"] == "verified"
    assert out["profiles"]["half_amplitude"]["fitting_nmse_floor"] is None
    assert out["profiles"]["half_amplitude"]["status"] == "numerically_unresolved"
