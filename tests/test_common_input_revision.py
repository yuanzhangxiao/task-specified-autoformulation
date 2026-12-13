"""Propose equation changes using only schedules, measurements and model paths."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import common_input_revision as common
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver


def example():
    spec = {
        "graph": {
            "variable_types": {"z": "differential", "y": "algebraic"},
            "sources": {"z": ["f"], "y": ["z"]},
            "initializers": {
                "z": {"mode": "map", "public_initials": ["y"], "state_initials": []}
            },
        },
        "formula": {
            "equations": {"z": "a*f", "y": "z"},
            "initializers": {"z": "y"},
            "parameters": {"a": 0.5},
        },
        "evidence": {"coordinate": "z"},
    }
    rows = []
    for j, amplitude in enumerate((0, 2, -1)):
        v = np.array([0, 1, 2, 1, 0], dtype=float) * amplitude
        measurements = 7 + np.r_[0, np.cumsum(v[:-1] + v[1:])]
        rows.append(
            {
                "trajectory_id": f"train_{j}",
                "time": list(range(5)),
                "inputs": {"f": [0.0] * 5, "vary": (v + 21).tolist()},
                "targets": {"y": measurements.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return spec, rows


def test_all_pairs_including_active_active_and_nonzero_reference():
    spec, rows = example()
    before = deepcopy(spec)
    prop = common.nominate(spec, rows)
    assert prop["status"] == "proposed" and prop["driver"] == "vary"
    assert prop["target"] == "y" and prop["equation"] == "z"
    assert len(prop["pairs"]) == 3
    assert common.schedule_pairs(rows[::-1], "vary") == prop["pairs"]
    assert len(common.schedule_pairs(rows[1:], "vary")) == 1
    assert prop["baseline"] == 21 and spec == before
    fit = {"parameters": {"a": 0.5}, "scales": {"y": 1.0}}
    for candidate in prop["candidates"]:
        assert candidate["formula"]["equations"]["y"] == "z"
        assert all(
            not k.get("public_initials")
            for n, k in candidate["graph"]["initializers"].items()
            if n != "z"
        )
        fitted = edits.fit_edit(candidate, fit, prop["pairs"], rows)
        assert fitted["status"] == "fitted"
        if candidate["revision"]["form"] == "direct":
            assert fitted["parameters"]["revisionGain0"] == pytest.approx(2, abs=1e-6)
        assert common.nominate(candidate, rows)["status"] == "covered"


@pytest.mark.parametrize(
    "issue",
    ["initial", "covariates", "two_inputs", "flat", "different_start", "no_effect"],
)
def test_preconditions(issue):
    spec, rows = example()
    for i, r in enumerate(rows):
        if issue == "initial":
            r["targets"]["y"][0] += i
        if issue == "covariates":
            r["covariates"] = {"x": i}
        if issue == "two_inputs":
            r["inputs"]["f"][-1] += i
        if issue == "flat":
            r["inputs"]["vary"] = [21.0] * 5
        if issue == "different_start":
            r["inputs"]["vary"][0] += i
        if issue == "no_effect":
            r["targets"]["y"] = [7.0] * 5
    assert common.nominate(spec, rows)["status"] == "abstain"


def test_explained_contrast_and_held_event_rejected():
    spec, rows = example()
    replay = {
        "curves": [
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": r["targets"],
            }
            for r in rows
        ],
        "scales": {"y": 2.0},
        "reasons": [],
    }
    result = common.nominate(spec, rows, replay=replay)
    assert result["status"] == "abstain" and "already explained" in result["reason"]
    with pytest.raises(ValueError, match="Different fitting"):
        common.nominate(spec, rows[::-1], replay=replay)
    rows[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="train"):
        common.nominate(spec, rows)


def test_nesting_and_domain_guard(monkeypatch):
    spec, rows = example()
    prop = common.nominate(spec, rows)
    child = prop["candidates"][0]
    fit = {"parameters": {"a": 0.5}, "scales": {"y": 1.0}}
    fitted = edits.fit_edit(child, fit, prop["pairs"], rows)
    contract = {
        "target_domains": {"y": "nonnegative"},
        "targets": ["y"],
        "required_inputs": ["vary"],
    }
    before = edits.checks.replay(spec, fit, rows, "train", contract)
    prop["targets"] = edits.contrasts(prop["pairs"], before["curves"], fit["scales"])
    monkeypatch.setattr(
        edits.checks,
        "training_checks",
        lambda *args: {
            "features": {"external_inputs_by_target": {"y": ["vary"]}},
            "reasons": [],
        },
    )
    verdict = edits.validate_edit(contract, child, fitted, prop, before, rows)
    assert not verdict["reasons"]
    assert all(x["ablation_error_sd"] == 0 for x in verdict["preservation"].values())
    solver.validate_formula(child["graph"], child["formula"])
