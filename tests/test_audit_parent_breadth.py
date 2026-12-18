"""Breadth diagnostics compare parent equations without running the fitter."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import candidate_fitting, integrated_specification
from autoformalism.staged_topology import content_hash
from scripts import audit_parent_breadth as audit
from tests.test_candidate_fitting import _case


def test_compare_registered_non_nested_rosters_and_resume(tmp_path, monkeypatch):
    c, s, train = _case()
    other = deepcopy(s)
    other["formula"]["parameters"]["a"] = 0.9
    source, root = tmp_path / "full", tmp_path / "audit"
    sealed_write(
        source / "plan.json",
        {
            "input": {"omitted": []},
            "code": {},
            "policy": {"training_only": True, "joint": True, "max_parents": 2},
        },
    )
    sealed_write(
        source / "intake.json", {"screen": integrated_specification.assess(c, train)}
    )
    decision = sealed_write(source / "decision.json", {"intake": "t", "work": {}})
    sealed_write(
        source / "roster.json", {"upstream": "t", "result": {"candidates": [s, other]}}
    )
    monkeypatch.setattr(audit.training, "_verify", lambda *_: (decision, c, train, {}))
    monkeypatch.setattr(audit.training.engine, "_identity", lambda: {})
    monkeypatch.setattr(
        candidate_fitting, "fit_candidate", lambda *_: pytest.fail("refit")
    )
    calls = []

    def generate(plan, rows, width):
        calls.append(width)
        assert plan["original"] == c and rows == train
        candidates = [s] * (width - 1) + [other]
        return {"candidates": candidates, "provenance": [{"origin": "fixture"}] * width}

    monkeypatch.setattr(audit.joint_construction, "generate", generate)
    result = audit.run(root, source)
    assert result["additional_fits"] == 0 and result["history"] is None
    large = result["widths"]["24"]
    assert large["registered_positions"] == [1, 24]
    assert large["unique"] == {"exact": 2, "structure": 1, "graph": 1, "equations": 1}
    assert audit.run(root, source) == result
    assert calls == list(audit.WIDTHS)
    (root / "width-2.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        audit.run(root, source)


def test_historical_edit_is_not_a_parent_and_training_inputs_must_match(tmp_path):
    _, s, _ = _case()
    proposal = tmp_path / "proposals" / "experiment.json"
    settings = {
        "inputs": {"experiment": {"training": "a", "prompt": "b"}},
        "limits": [1],
    }
    data = {"fold_sha256": "a", "prompt_sha256": "b"}
    entry = {"spec": s}
    sealed_write(
        proposal,
        {
            "upstream": content_hash([settings, "experiment"]),
            "result": {"shortlist": [entry]},
        },
    )
    key = "experiment-01"
    plan = sealed_write(
        tmp_path / "plan.json",
        {
            "settings": settings,
            "jobs": {key: entry | {"task": "experiment", "index": 1}},
        },
    )
    pin = plan["artifact_sha256"]
    edited = {"audit": {"nmse": 0.1}, "fit": {"parameters": {"a": 1}, "evaluations": 4}}
    receipt = sealed_write(
        tmp_path / "fits" / f"{key}.json",
        {
            "upstream": content_hash([pin, key]),
            "result": {
                "fit": {"evaluations": 8},
                "choice": "edited",
                "attempts": {"edited": edited},
            },
        },
    )
    sealed_write(
        tmp_path / "frozen.json",
        {
            "plan": pin,
            "receipts": {key: receipt["artifact_sha256"]},
            "ordered": {"1": {"experiment": [key]}},
        },
    )
    rows, history = audit._history(proposal, data)
    assert history["ranked_survivors"] == [1]
    assert (history["parent_calls"], history["edit_calls"]) == (8, 4)
    match = rows[0] | {"missing_inputs": ["required"], "missing_paths": []}
    panels = {2: {"rows": [], "unique": {}}, 6: {"rows": [match], "unique": {}}}
    result = audit._compare(panels, rows)
    parent = result["historical_parent_matches"]["1"]
    assert parent["first_tested_width"] == 6 and parent["exact_positions"] == {"6": [1]}
    assert parent["historical_choice"] == "edited" and parent["historical_nmse"] == 0.1
    assert result["widths"]["6"]["missing_required_input_or_path"] == 1
    with pytest.raises(ValueError, match="training task"):
        audit._history(proposal, data | {"fold_sha256": "wrong"})


def test_reject_partial_fold_before_loading_rows(tmp_path):
    source = tmp_path / "partial"
    sealed_write(source / "plan.json", {"input": {"omitted": ["train_0"]}})
    with pytest.raises(ValueError, match="full training"):
        audit.run(tmp_path / "out", source)
