"""The report must preserve signed data, review coverage, and isolation from scripts."""

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.effect_verifier import report, report_data


def test_agreement_separates_coverage_from_claims_and_excludes_invalid_ballots():
    def ballots(coverage, role="required", parsed=True, wording="Generic"):
        item = {"role": role, "property": "u1/y1/upstream"}
        answer = {"coverage": coverage, "items": [item]}
        vote = {"status": "parsed", "answer": answer}
        return {
            "rows": [
                {
                    "arm": "main",
                    "key": "a",
                    "line": "L1",
                    "statement": wording,
                    "ballots": [vote, vote if parsed else {"status": "duplicate"}],
                }
            ]
        }

    def compare(other):
        return report_data.agreement(ballots("complete"), other, {"a/full": "A"})[0]

    same = compare(ballots("incomplete"))
    assert same["identical"] == [("required", "u1/y1/upstream")]
    assert (same["main"], same["repeat"]) == (2, 0)
    assert not compare(ballots("incomplete", role="optional"))["identical"]
    assert not compare(ballots("complete", parsed=False))["identical"]
    with pytest.raises(ValueError, match="Different statement"):
        compare(ballots("complete", wording="Changed"))


def test_response_denominator_excludes_probes_and_incomplete_tests():
    check = {
        "kind": "upstream",
        "role": "required",
        "status": "consistent",
        "basis": "analytic",
        "positive": {"effect": {"quantity": "via"}},
    }
    missed = {
        "kind": "upstream",
        "role": "required",
        "status": "conflict",
        "basis": "graph",
    }
    item = {"checks": [check, missed], "optional": [dict(check, role="optional")]}
    inputs = {"task": {"models": {"slot": {"cases": {"effects": item}}}}}
    assert report_data.questions_by_kind(inputs) == {
        "upstream": {
            "total": 2,
            "consistent": 1,
            "conflict": 1,
            "intervention": 1,
            "analytic": 1,
        }
    }
    item["checks"].extend(item["optional"])
    with pytest.raises(ValueError, match="Nonbinding"):
        report_data.questions_by_kind(inputs)


def test_display_roundtrip_and_bad_schedule():
    data = {
        "time": [0, 1 / 3, 1],
        "inputs": {"u": [-1.0, 0, 1.0]},
        "targets": {"y": [0, 0.25, 1]},
        "trajectory_id": "x",
    }
    cases = report_data.training({"events": [data]})
    a = cases[0]
    assert a["time"] == data["time"]
    assert np.array_equal(
        np.frombuffer(base64.b64decode(a["data"]["u"]), dtype="<f4"), [-1, 0, 1]
    )
    with pytest.raises(ValueError):
        report_data.training({"events": [data, data]})
    for patch in (
        {"time": [0, 1, 1]},
        {"inputs": {"u": [1, 2]}},
        {"targets": {"y": [1, 2, np.nan]}},
    ):
        with pytest.raises(ValueError):
            report_data.training({"events": [data | patch]})


def test_mismatched_ports_refused():
    item = {
        "predicted": [{"out": [1, 0]}],
        "trace": {
            "sizes": [2],
            "rows": [{"source": "a", "target": "b", "series": {"via": [0, 1]}}],
        },
    }
    case = [{"time": [0, 1]}]
    assert report_data.traces(item, case, [{"source": "a", "target": "b"}])[
        "start"
    ] == [0, 2]
    with pytest.raises(ValueError):
        report_data.traces(item, case, [{"source": "a", "target": "wrong"}])


def test_html_escapes_close_tag_and_spreadsheet_formulas():
    payload = {"text": "</script><script>DEMO & DATA</script>"}
    doc = report.html(payload)
    assert payload["text"] not in doc
    embedded = doc.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded) == payload
    text = report.as_csv([{"name": " +123", "n": -5}])
    assert list(csv.reader(io.StringIO(text)))[1] == ["' +123", "-5"]
    with pytest.raises(ValueError):
        report.as_csv([{"x": 5}, {}])


def test_local_output_refuses_link(tmp_path: Path):
    path = tmp_path / "report"
    report.atomic(path, "one")
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        report.atomic(link, "two")
    assert path.read_text() == "one"
