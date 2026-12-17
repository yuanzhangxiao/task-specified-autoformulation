"""A generated variant is not a label for the unknown dynamics."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import specification_revision as rev
from scripts import audit_specification_decisions as audit


def _archive(source, *, mutate=None):
    init = "common_hidden_preparation"
    tasks, inputs, numerical = {}, {}, {}
    for task, memory, confounded in [
        ("delayed", 1, 0),
        ("immediate", 0, 0),
        ("mixed", 1, 1),
    ]:
        data = [
            {
                "trajectory_id": f"train_{v}",
                "time": [0, 1, 2],
                "inputs": {"x": [0, v, 0]},
                "targets": {"y": [0, v, memory * v]},
                "auxiliaries": {"z": [0, confounded * v, 0]},
                "covariates": {},
            }
            for v in [0, 1]
        ]
        ev = rev.screen(data, initialization=init, errors={"y": 0.1})["x"]
        tasks[task] = {
            "x": {
                "evidence": ev,
                "cases": {k: rev.decide(c, ev) for k, c in rev.variants("x").items()},
            }
        }
        inputs[task] = {
            "contract": {"required_inputs": ["x"], "initialization_mode": init}
        }
        numerical[task] = {
            "x": {
                "confidence": "numerical_support" if confounded else "unresolved",
                "passing_edits": [{"target": "y"}] if confounded else [],
                "parents_screened": confounded,
                "already_explained": [],
            }
        }
    if mutate:
        mutate(tasks["delayed"]["x"])
    d = sealed_write(
        source / "diagnosis.json",
        {"tasks": tasks, "settings": {"inputs": inputs, "error_sd": [0.01]}},
    )
    sealed_write(
        source / "report.json",
        {"diagnosis": d["artifact_sha256"], "numerical": numerical},
    )


def test_decisions_reference_limits_and_resume(tmp_path):
    output = tmp_path / "results"
    _archive(tmp_path)
    first = audit.run(tmp_path, output)
    assert first == audit.run(tmp_path, output)
    for kind in ("incorrect", "reference", "incomplete"):
        s = first["by_type"][kind]
        assert s["agreement"] == s["decided"] == 2
        assert s["abstentions"] == s["numerical_hints_among_abstentions"] == 1
        assert s["reference_accuracy_given_scored"] == 1
    for kind in ("ambiguous", "over_restrictive"):
        s = first["by_type"][kind]
        assert s["decided"] == s["reference_silent"] == 1
        assert s["abstentions"] == 2
        assert s["reference_accuracy_given_scored"] is None
    mixed = first["rows"][-1]
    assert mixed["cases"]["incorrect"]["score"] == "abstention"
    report = (output / "REPORT.md").read_text()
    assert "train_0 / train_1" in report
    assert "Unscored" in report


def test_wrong_conclusion_does_not_get_credit():
    decision = {
        "confidence": "conditional_deduction",
        "judgement": "contradicted",
        "proposal": [[rev.NONE]],
    }
    assert audit.assess("incorrect", decision) == "disagreement"


@pytest.mark.parametrize("change", ["seal", "case", "tie", "different_values"])
def test_refuse_unverifiable_results(tmp_path, change):
    def mutate(record):
        witness = record["evidence"]["excluded"][rev.NOW]["y"]
        if change == "tie":
            witness["tolerance"] = 0.5
        if change == "different_values":
            witness["driver_values"] = [0, 1]
        if change == "case":
            record["cases"]["incorrect"]["proposal"] = [[rev.NONE]]

    _archive(tmp_path, mutate=mutate)
    if change == "seal":
        (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match=r"digest|witness|replay"):
        audit.audit(tmp_path)
