"""The list selector is independent of subsequent context and can abstain."""

import json

import pytest

from autoformalism.research import formal_language, selected_reader

DATA = {
    "channels": {
        "targets": ["B"],
        "external_inputs": ["A"],
        "auxiliaries": [],
        "fixed_covariates": [],
    },
    "lines": {
        "L1": "The inlet (A) and output (B) are recorded.",
        "L2": "The output must respond to the inlet.",
        "L3": "Some future condition may apply.",
    },
}


def _run(selection, log):
    def respond(stage, packet):
        body = json.loads(packet["messages"][1]["content"])
        log.append((stage, body))
        if stage == "selection":
            return selection
        if stage == "definitions":
            ans = {"extra": [], "scope": next(iter(body["text"].values()))}
            if "L1" in body["text"]:
                ans["listed"] = {"A": "inlet", "B": "output"}
            return ans
        if stage == "mechanism":
            return {"kind": "influence"}
        if stage == "qualification":
            return {"delay_quote": "", "nonlinear_feedback_quote": ""}
        assert stage == "participants"
        return {"source": "A", "target": "B"}

    return selected_reader.interpret(
        DATA, formal_language.questions(DATA, None)["instructions"], respond
    )


def test_selector_keeps_permission_and_excludes_future_notes():
    log = []
    result = _run(
        {
            "effects": [
                {"evidence": "L3", "force": "optional"},
                {"evidence": "L2", "force": "required"},
            ]
        },
        log,
    )
    assert log[0] == ("selection", DATA)
    first, second = [body for stage, body in log if stage == "participants"]
    assert list(first["focus"]) == ["L2"] and list(first["scope_notes"]) == ["L1"]
    assert "future condition" not in json.dumps(first)
    assert second["previous_decisions"][0]["force"] == "required"
    assert second["obligation"] == "optional"
    assert result["claims"]["m2"]["evidence"] == ["L3"]


def test_empty_selection_is_different_from_failed_query():
    log = []
    row = _run({"effects": []}, log)
    assert not row["issues"] and not row["claims"]
    assert {name for name, _ in log} == {"selection", "definitions"}
    assert _run(None, [])["issues"] == ["selection incomplete"]
    with pytest.raises(ValueError):
        _run({"effects": [{"force": "required", "evidence": "L9"}]}, [])


def test_short_reader_preserves_rejected_calls_and_valid_empty_lists():
    from autoformalism.research import short_specification as short

    def ask(stage, packet):
        if stage == "selection":
            return {"effects": []}
        assert stage == "definitions"
        return {"listed": {"A": "inlet", "B": "output"}, "extra": [], "scope": ""}

    text = DATA["lines"]["L1"]
    result = short.read(text, DATA["channels"], ask)
    assert result["status"] == "draft" and not result["contract"]["statements"]
    failed = short.read(text, DATA["channels"], lambda *_: None)
    assert failed["status"] == "clarification_required"
    assert "selection incomplete" in failed["contract"]["issues"]
    with pytest.raises(ValueError, match="short specifications"):
        short.packet("\n".join([text] * 11), DATA["channels"])
