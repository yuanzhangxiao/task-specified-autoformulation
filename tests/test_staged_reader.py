"""Check staged public reading with scripted 20B choices and no project data."""

import json
from collections import Counter

import pytest
from jsonschema import Draft202012Validator

from autoformalism.research import formal_relations as rel
from autoformalism.research import staged_reader as reader

CHANNELS = {
    "targets": ["P", "Q"],
    "external_inputs": ["D"],
    "auxiliaries": [],
    "fixed_covariates": [],
}
LINES = {
    "L10": "A relay response (x) is unobserved.",
    "L1": "The relay response must alter the second output after a delay.",
    "L2": "Changes of the first output may affect the relay response.",
    "L3": "The voltage D drives the first output P and the second output Q.",
}
HINTS = {"m1": ["L1"], "m2": ["L2"]}


def _script(trace, *, cover=True):
    """The stand-in forgets an explicitly introduced hidden symbol at first."""

    def respond(stage, packet):
        schema = packet["schema"]
        Draft202012Validator.check_schema(schema)
        doc = json.loads(packet["messages"][1]["content"])
        trace.append((stage, doc))
        if stage == "definitions":
            row = {"extra": []}
            if "scope" in schema["properties"]:
                row["scope"] = ""
            if "L10" in doc["text"]:
                row["possible"] = {"x": ""}
            if "L3" in doc["text"]:
                row["listed"] = {
                    "P": "first output",
                    "Q": "second output",
                    "D": "voltage",
                }
            return row
        if stage == "coverage":
            return {"x": "relay response" if cover else "?"}
        line = next(iter(doc["focus"]))
        if stage == "obligation":
            return {"force": {"L1": "required", "L2": "optional"}.get(line, "context")}
        if stage == "mechanism":
            return {"kind": "influence"}
        if stage == "qualification":
            return {
                "delay_quote": "after a delay" if line == "L1" else "",
                "nonlinear_feedback_quote": "",
            }
        assert stage == "participants"
        if not cover:
            return {"source": "?", "target": "?"}
        return (
            {"source": "x", "target": "Q"}
            if line == "L1"
            else {"source": "P", "target": "x"}
        )

    return respond


@pytest.mark.parametrize("arm", ["whole", "serial"])
@pytest.mark.parametrize("hints", [None, HINTS])
def test_late_hidden_declaration_and_running_requirement_record(arm, hints):
    trace = []
    item = {
        "data": {"lines": LINES, "channels": CHANNELS, "private": "sensitive"},
        "spans": hints,
    }
    result = reader.interpret(item, arm, _script(trace))
    contract = rel.compile_contract(result, result["relations"])
    assert not contract["issues"]
    assert "sensitive" not in json.dumps(trace)
    assert contract["quantities"]["x"]["group"] == "hidden"
    first, second = contract["statements"].values()
    assert first["force"] == "required" and first["relation"] == {
        "type": "influence",
        "source": "x",
        "target": "Q",
        "delay": "required",
        "feedback": "unspecified",
    }
    assert second["force"] == "optional" and second["relation"]["source"] == "P"
    counts = Counter(stage for stage, _ in trace)
    assert counts["definitions"] == (4 if arm == "serial" else 1)
    assert counts["obligation"] == (2 if hints else 4)
    assert counts["mechanism"] == counts["participants"] == 2
    assert counts["coverage"] == 1
    seen = [v for k, v in trace if k == "participants"]
    assert not seen[0]["previous_decisions"]
    assert seen[1]["previous_decisions"] == [first]
    if arm == "serial":
        assert [list(v["text"]) for k, v in trace if k == "definitions"] == [
            ["L1"],
            ["L2"],
            ["L3"],
            ["L10"],
        ]
        assert all("document" not in row for _, row in trace)
        assert "voltage D drives" not in json.dumps(seen)
    else:
        assert seen[0]["document"] == LINES


def test_hidden_omission_is_flagged_and_unresolved_binding_is_allowed():
    row = reader.interpret(
        {"data": {"lines": LINES, "channels": CHANNELS}, "spans": HINTS},
        "whole",
        _script([], cover=False),
    )
    assert "Unresolved declaration x" in row["issues"]
    assert rel.compile_contract(row, row["relations"])["statements"]["m1"][
        "relation"
    ] == {"type": "unclear"}


@pytest.mark.parametrize(
    "kind,answer",
    [
        (
            "storage",
            {
                "level": "b",
                "supply": "a",
                "area": "c",
                "threshold": "d",
                "transfer": "excluded",
            },
        ),
        (
            "balance",
            {"stock": "b", "transport": True, "production": False, "exchange": True},
        ),
        (
            "removal",
            {"source": "a", "stock": "b", "rate": "latent", "background": "none"},
        ),
    ],
)
def test_typed_choice_precedes_roles(kind, answer):
    visits = []

    def reply(stage, packet):
        visits.append(stage)
        if stage == "mechanism":
            return {"kind": kind}
        if stage == "qualification":
            return {"delay_quote": "with lag"}
        assert packet["schema"]["properties"].keys() == answer.keys()
        return answer

    record = {"focus": {"L1": "process with lag"}, "dictionary": dict.fromkeys("abcd")}
    result = reader._resolve(reply, record, [])
    assert visits[0] == "mechanism" and visits[-1] == "participants"
    assert result["type"] == kind
    assert result.items() >= answer.items()
    if kind == "removal":
        assert result["delay"] == "required"


def test_no_silent_downgrade_or_invented_quote():
    for quote in ("", "extra oscillation", "nonlinear feedback"):

        def response(*args, quote=quote):
            return {"delay_quote": "", "nonlinear_feedback_quote": quote}

        issues = []
        row = reader._timing(
            response,
            {"focus": {"L1": "Include nonlinear feedback."}},
            "influence",
            issues,
        )
        assert bool(issues) == (quote != "nonlinear feedback")
        assert (row["feedback"] == "nonlinear") == (not issues)


def test_no_late_name_injection_or_malformed_type():
    spec = reader._obj(**reader._binding("balance", ["x"]))
    good = {"stock": "x", "transport": True, "production": True, "exchange": False}
    reader.validate(spec, good)
    for patch in [{"stock": "not listed"}, {"exchange": 0}, {"unrequested": "z"}]:
        with pytest.raises(ValueError):
            reader.validate(spec, good | patch)
    with pytest.raises(ValueError):
        reader.interpret({}, "mystery", lambda *_: None)


def test_missing_claim_decision_remains_an_error():
    item = {"data": {"lines": LINES, "channels": CHANNELS}, "spans": HINTS}
    row = reader.interpret(item, "serial", lambda *_: None)
    assert row["issues"]
    contract = rel.compile_contract(row, row["relations"])
    assert all(
        v["relation"] == rel.UNKNOWN for v in rel.legacy(contract, CHANNELS).values()
    )


def test_paired_report_separates_wins_and_escapes_the_original_text():
    from scripts import report_staged_reader as report

    sample = {
        "whole": {"a": {"exact": True}, "b": {"exact": False}},
        "serial": {"a": {"exact": False}, "b": {"exact": False}},
    }
    assert report._paired(sample, ["a", "b"]) == [0, 1, 0, 1]
    item = {
        "data": {
            "lines": LINES | {"L1": "<script>test()</script>"},
            "channels": CHANNELS,
        },
        "spans": HINTS,
    }
    row = {"exact": True, "issues": [], "expected": []}
    c = {"statements": {}}

    def pair(value):
        return {arm: {"blind/k": value} for arm in report.ARMS}

    markup = report._example(
        "blind/k", item, pair(row), pair(c), pair([]), {"blind/k": {}}
    )
    assert "<script>" not in markup and "&lt;script&gt;" in markup


def test_location_check_counts_false_claims_separately_from_selected_roles():
    from scripts import report_staged_reader as report

    c = {
        "force": "required",
        "evidence": ["L2"],
        "relation": {
            "type": "influence",
            "source": "P",
            "target": "Q",
            "delay": "required",
            "feedback": "unspecified",
        },
    }
    extra = c | {"evidence": ["L1"]}
    k = "novel/check"
    truth = {"expected": [c], "returned_claims": 2, "correct_cited": 1, "hidden": True}
    rows = {arm: {k: truth} for arm in report.ARMS}
    results = {arm: {k: {"statements": {"m1": extra, "m2": c}}} for arm in report.ARMS}
    html = report._locations({k: {"data": {"lines": LINES}}}, rows, results)
    assert html.count("<td>1/3</td>") == 2
    with pytest.raises(ValueError):
        report._locations(
            {k: {"data": {"lines": LINES}}},
            rows,
            {arm: {k: {"statements": {"m1": c, "m2": c}}} for arm in report.ARMS},
        )
