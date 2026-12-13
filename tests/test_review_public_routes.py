"""Archived profiles are used only during post-selection review."""

from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.research import common_balance, common_prompt
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import review_public_routes as review
from scripts import run_automatic_construction as base


def _case(pattern):
    (packet,) = base.PUBLIC.glob(pattern)
    rows = base.events(packet, "train")
    prompt = (packet / "proposer_prompt.txt").read_text()
    return packet, common_prompt.interpret(prompt, rows), rows


def test_reviewed_single_target_path_uses_no_temperature_heuristic():
    packet, contract, _ = _case("*dalla_man_t1_canonical_named_hard*")
    profile = review._profile(
        packet,
        read_seal(packet / "specification.json"),
        (packet / "proposer_prompt.txt").read_text(),
    )
    assert profile["mode"] == "system"
    assert profile["required_paths"][0]["source"] == contract["external_inputs"][0]
    assert [r["expected_sign"] for r in profile["directions"]] == [1]


def test_unsigned_path_checks_fitted_dependence_without_memory():
    packet, contract, rows = _case("*dalla_man_t1_perturbed_named_hard*")
    (x,), (y,) = contract["external_inputs"], contract["targets"]
    graph = {
        "variable_types": {y: "differential"},
        "initializers": {y: {"mode": "observed_initial", "channel": y}},
        "sources": {y: [x]},
    }
    formula = {
        "equations": {y: f"a*{x}"},
        "parameters": {"a": 1.0},
        "initializers": {},
    }
    spec = {"graph": graph, "formula": formula, "evidence": {"assignments": []}}
    for gain, verdict in [(1.0, "verified"), (0.0, "failed")]:
        fit = {
            "status": "fitted",
            "parameters": {"a": gain},
            "graph_sha256": content_hash(graph),
            "formula_sha256": content_hash(formula),
            "effective_sources": solver._effective_sources(graph, formula, {"a": gain}),
        }
        audit = review.audit(packet, contract, spec, fit, rows)
        assert audit["status"] == verdict and audit["signed_checks"] == []
        assert "No independent signed check was requested." in audit["limitations"]


def test_unitless_review_checks_effective_memory_without_assigning_a_sign(
    monkeypatch, tmp_path
):
    from autoformalism.research import common_construction as generate

    packet, contract, train = _case("*alien_device*easy*")
    spec = generate.generate(contract, train, 1)["shortlist"][0]["spec"]
    fit = solver.fit_formula(
        spec["graph"], spec["formula"], train, **(base.BUDGET | {"max_evaluations": 10})
    )
    saved = deepcopy(spec)
    original = Path.open

    def logged(path, *args, **kwargs):
        assert path.name not in {"val.json", "test.json", "scores.json"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", logged)
    result = review.audit(packet, contract, spec, fit, train)
    assert result["status"] == "verified", result
    assert result["signed_checks"] == []
    assert result["reviewed_paths"][0]["kind"] == "delayed_path"
    assert saved == spec
    spec["evidence"]["assignments"] = []
    result = review.audit(packet, contract, spec, fit, train)
    assert (
        result["status"] == "failed" and "missing required memory" in result["reasons"]
    )
    monkeypatch.setattr(review, "CONFIGS", tmp_path)
    result = review.audit(packet, contract, saved, fit, train)
    assert result["status"] == "unavailable" and result["limitations"]


@pytest.mark.parametrize("noise", [0, 1])
def test_directed_storage_proof_applies_to_both_noise_levels(noise):
    packet, contract, rows = _case(f"*detention_coupled_noise{noise}_v1")
    spec = common_balance.generate(contract, rows)[0]
    graph, formula = spec["graph"], spec["formula"]
    params = formula["parameters"]
    fit = {
        "status": "fitted",
        "parameters": params,
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
        "effective_sources": solver._effective_sources(graph, formula, params),
    }
    assert review.audit(packet, contract, spec, fit, rows)["status"] == "verified"
    with pytest.raises(ValueError, match="train"):
        review.audit(
            packet, contract, spec, fit, [rows[0] | {"trajectory_id": "val_000"}]
        )
    formula["equations"]["h_down"] = "2*(" + formula["equations"]["h_down"] + ")"
    with pytest.raises(ValueError, match="Fitted dependencies"):
        review.audit(packet, contract, spec, fit, rows)
    fit["formula_sha256"] = content_hash(formula)
    failed = review.audit(packet, contract, spec, fit, rows)
    assert failed["status"] == "failed" and "cancellation" in failed["reasons"][0]
