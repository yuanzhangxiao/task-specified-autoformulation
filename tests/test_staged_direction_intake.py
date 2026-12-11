"""Verify the fitting/trajectory boundary of a staged directional replay."""

from collections import Counter
from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import staged_direction_intake as intake


@pytest.mark.skipif(
    not all(p.exists() for p in (intake.TRAINING, intake.BRIDGE, intake.FIT)),
    reason="The staged bridge archive is not present",
)
def test_entire_archived_t2_roster_is_training_only(monkeypatch):
    original = Path.read_text

    def training_only(path, *args, **kwargs):
        assert path.name not in {"validation.json", "val.json", "test.json"}
        assert path.parent.name not in {"scores", "eligibility-scores"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", training_only)
    sources = intake.load_bridge()
    rows = sources["rows"]
    assert Counter(r["status"] for r in rows) == {
        "fitted": 2,
        "fit_failed": 2,
        "excluded_before_fit": 4,
    }
    assert len({r["id"] for r in rows}) == len(rows)
    assert sources["provenance"]["trajectories_sha256"] == content_hash(
        sources["training"]
    )
    fitted = [r for r in rows if r["status"] == "fitted"]
    assert all(r["historical_eligible"] for r in fitted)
    assert len({r["formula"]["equations"]["U"] for r in fitted}) == 1
    assert len({r["fit_receipt_sha256"] for r in fitted}) == 2


def test_eligible_slot_rejects_vector_from_different_equation(tmp_path):
    graph = {
        "variable_types": {"y": "differential"},
        "sources": {"y": ["u"]},
        "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
    }
    formula = {"equations": {"y": "a*u"}, "parameters": {"a": 1.0}, "initializers": {}}
    plan = {"artifact_sha256": "original-plan"}
    fit = {
        "status": "fitted",
        "formula_sha256": "different-structure",
        "graph_sha256": content_hash(graph),
        "training_nmse": 0.1,
        "parameters": {"a": 2.0},
    }
    path = tmp_path / "fit.json"
    receipt = sealed_write(path, {"plan": "original-plan", "slot": 0, "result": fit})
    record = {
        "prefit_status": "eligible",
        "status": "fitted",
        "fit_receipt": receipt["artifact_sha256"],
        "rank": 0,
        "training_nmse": 0.1,
    }
    with pytest.raises(ValueError, match="different graph or formula"):
        intake._fit_result(path, plan, record, graph, formula)
    with pytest.raises(ValueError, match="does not match"):
        intake._fit_result(path, plan, record | {"rank": 1}, graph, formula)
    with pytest.raises(ValueError, match="pre-fit exclusion"):
        intake._fit_result(
            path, plan, record | {"prefit_status": "pointwise_conflict"}, graph, formula
        )
