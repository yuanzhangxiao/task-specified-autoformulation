"""A scientific explanation is a view of existing, authenticated choices."""

import json
from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import cli, evidence, explain, pipeline
from tests.test_model_discovery_inputs import fresh
from tests.test_model_discovery_pipeline import one


def test_cli_requires_the_frozen_selection(tmp_path, monkeypatch, capsys):
    one(monkeypatch)
    packet, s, d = fresh(tmp_path)
    result = pipeline.run(packet, s, d)
    pin = result[ids.DIGEST]
    tag = explain.run(packet, s, d, pin)
    report = ids.read(d / "interpretation.json", tag)
    cli.main(["review", str(packet), str(d), pin, tag])
    card = json.loads(capsys.readouterr().out)
    starts = card.pop("preparation")
    assert starts["rank"] == 1
    assert starts["minimum_additional_starts_for_full_rank"] == 0
    assert card == evidence.review(result, report)
    assert card["physical_identity"] == "unestablished"
    assert card["strategies"]["revision"]["forecast"]["supported_reading"]
    with pytest.raises(ValueError, match="measurement"):
        evidence.review(result, report, {"interpretation": "other"})
    with pytest.raises(ValueError, match="roster"):
        evidence.review(result, report | {"mapping": {}})
    broken = deepcopy(report)
    broken["models"][report["mapping"]["revision"]["forecast"]]["identity"] = "assumed"
    with pytest.raises(ValueError, match="Inconsistent"):
        evidence.review(result, broken)


def test_exploratory_prediction_does_not_become_evidence_for_a_role():
    c = {
        "assignment": {"status": "unlinked", "eligible": []},
        "role": {"status": "no_coordinate"},
        "role_contrast": {"status": "no_coordinate"},
        "all": {"status": "estimated", "nmse": 1e-18},
        "role_positive": {},
        "contrast": {"ratio": 0.01},
        "monotone": {},
    }
    base = {"status": "ready", "sensors": {"k": c}}
    example = {
        "models": {"m": {"primary": base, "refined": base, "sensitivity": None}},
        "references": {
            "k": {key: {} for key in ("clock", "supplied", "observed", "constant")}
        },
    }
    report = evidence.sensor_view(example, "m")["channels"]["k"]
    assert report["role"]["affine"] is None
    assert report["exploratory_any_coordinate"]["affine"] == 1e-18


def test_preliminary_explanation_does_not_overwrite_refinement():
    original = {"basis": "incomplete_counteraction", "status": "unresolved"}
    point = {"actor": "z2", "pairs": 3, "pass": True}
    claim = {
        "basis": "same_actor_two_solvers",
        "status": "consistent",
        "refinement": [point | {"points": [{"step": 2}]}],
        "evidence": original | {"matched": 3, "reproduced": 3},
    }
    item = {
        "claim": claim,
        "conditional_process": {"status": "out_of_scope"},
        "participants": ["z2"],
    }
    (row,) = evidence.statements({"findings": [item]})
    assert row["basis"] == claim["basis"]
    assert row["status"] == claim["status"]
    assert row["before_refinement"] == original
    assert row["refinement"] == [point]
    assert row["matched"] == 3
