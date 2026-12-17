"""Toy ramp integral with an analytic solution, independent of the panel."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import transfer_panel_audit as audit
from autoformalism.staged_topology import content_hash


def _toy():
    targets = ["velocity", "distance"]
    contract = {
        "targets": targets,
        "external_inputs": ["acceleration"],
        "target_domains": dict.fromkeys(targets, "nonnegative"),
    }
    graph = {
        "variable_types": dict.fromkeys(targets, "differential"),
        "sources": {"velocity": ["acceleration"], "distance": ["velocity"]},
        "initializers": {
            n: {"mode": "observed_initial", "channel": n} for n in targets
        },
    }
    formula = {
        "equations": {"velocity": "gain*acceleration", "distance": "velocity"},
        "initializers": {},
        "parameters": {"gain": 0.5},
    }
    fit = {
        "status": "fitted",
        "scales": {"velocity": 2.0, "distance": 3.0},
        "parameters": {"gain": 1.0},
        "rk4_substeps": 4,
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
    }
    rows = []
    for i in range(2):
        for arm, a in (("off", 0), ("on", i + 1)):
            rows.append(
                {
                    "trajectory_id": f"audit_{i:02}_{arm}",
                    "time": [0, 1, 2, 3],
                    "inputs": {"acceleration": [0, a, 0, 0]},
                    "covariates": {},
                    "auxiliaries": {},
                    "targets": {
                        "velocity": [0, a / 2, a, a],
                        "distance": [i, i + a / 6, i + a, i + 2 * a],
                    },
                }
            )
    spec = {"graph": graph, "formula": formula, "evidence": {}}
    return contract, rows, spec, fit


def test_frozen_equations_use_only_initial_observations_on_both_grids(monkeypatch):
    original = audit.solver._Rollout.record
    calls = []

    def record(self, row):
        assert all(len(set(v)) == 1 for v in row.targets.values())
        calls.append(row.trajectory_id)
        return original(self, row)

    monkeypatch.setattr(audit.solver._Rollout, "record", record)
    packet = _toy()
    before = deepcopy(packet)
    result = audit.score(*packet)
    assert packet == before
    assert len(calls) >= 8
    assert result["status"] == "scored" and result["passed"]
    assert result["nmse"] < 1e-24
    assert len(result["pairs"]) == 4
    assert all(p["start"] == 1 and p["adequate"] for p in result["pairs"])
    json.dumps(result, allow_nan=False)


def test_peak_scores_signed_contrast_at_measured_peak_with_training_scales():
    c, rows, spec, fit = _toy()
    rows[1]["targets"]["distance"][1] = 4
    result = audit.score(c, rows[::-1], spec, fit)
    assert not result["passed"]
    expected = ((4 - 1 / 6) / 3) ** 2 / (3 * 4)
    assert result["nmse"] == pytest.approx(expected / 2)
    assert result["per_target"]["distance"] == pytest.approx(expected)
    (miss,) = (p for p in result["pairs"] if not p["adequate"])
    assert miss["on"] == "audit_00_on" and miss["off"] == "audit_00_off"
    assert miss["target"] == "distance" and miss["peak_time"] == 1
    assert miss["peak"] == pytest.approx(1 - 1 / 24)
    assert miss["waveform"] == pytest.approx((4 - 1 / 6) / 21**0.5)


def test_insufficient_signal_and_domain_failures_cannot_pass():
    c, rows, spec, fit = _toy()
    rows[1]["targets"]["velocity"] = [0] * 4
    result = audit.score(c, rows, spec, fit)
    assert not result["passed"]
    (weak,) = (p for p in result["pairs"] if not p["informative"])
    assert weak["peak"] is weak["waveform"] is None
    json.dumps(result, allow_nan=False)
    fit["parameters"]["gain"] = -1.0
    result = audit.score(c, rows, spec, fit)
    assert not result["passed"] and result["status"] == "replay_failed"
    assert "velocity domain" in result["reasons"]


def test_refuse_wrong_ids_layout_starts_and_fit_identity():
    c, rows, spec, fit = _toy()
    for bad in (rows[:-1], [rows[0] | {"trajectory_id": "train_00"}, *rows[1:]]):
        with pytest.raises(ValueError, match="audit"):
            audit.score(c, bad, spec, fit)
    with pytest.raises(ValueError, match="locked fit"):
        audit.score(c, rows, spec, fit | {"graph_sha256": "unbound"})
    with pytest.raises(ValueError, match="locked fit"):
        audit.score(c, rows, spec, fit | {"scales": {"velocity": 1.0}})
    rows[0]["targets"]["velocity"][0] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        audit.score(c, rows, spec, fit)
