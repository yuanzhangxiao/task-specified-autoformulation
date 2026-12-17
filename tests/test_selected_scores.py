"""Check scientific meaning separately from sentence selection and citations."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.score_selected_reader import score

LINK = {
    "type": "influence",
    "source": "u",
    "target": "v",
    "delay": "required",
    "feedback": "unspecified",
}
GENERIC = LINK | {"delay": "unspecified"}
LABEL = {
    "claims": [{"force": "required", "evidence": "L3", "relation": LINK}],
    "names": {"u": "speed", "v": "acceleration"},
    "hidden": ["u"],
}


def _reading(*claims):
    return {
        "quantities": {
            "u": {"group": "hidden", "description": True, "phrase": "speed"},
            "v": {"group": "targets", "description": True, "phrase": "acceleration"},
        },
        "claims": {
            f"m{i}": {"force": force, "evidence": [line]}
            for i, (line, force, _) in enumerate(claims, 1)
        },
        "relations": {f"m{i}": r for i, (_, _, r) in enumerate(claims, 1)},
        "issues": [],
    }


def test_redundant_requirement_retains_meaning_and_loses_literal_match():
    record = _reading(("L2", "required", GENERIC), ("L3", "required", LINK))
    saved = deepcopy(record)
    row = score(record, LABEL)
    assert row["semantic"] and not row["exact"] and not row["supported"]
    assert not row["selector_exact"] and row["selected_lines"] == 2
    assert row["correct_lines"] == row["expected_lines"] == 1
    assert row["correct_claims"] == row["correct_cited"] == 1
    assert record == saved
    # The same logical reduction applies on the reference side.
    label = deepcopy(LABEL)
    label["claims"].append({"force": "required", "evidence": "L2", "relation": GENERIC})
    assert score(_reading(("L3", "required", LINK)), label)["semantic"]


def test_distinguish_location_force_and_meaning():
    row = score(_reading(("L1", "required", LINK)), LABEL)
    assert row["semantic"] and row["exact"] and not row["supported"]
    assert not row["selector_exact"] and row["correct_lines"] == 0
    row = score(_reading(("L3", "optional", LINK)), LABEL)
    assert row["selector_exact"] and not row["force_lines"] and not row["semantic"]
    row = score(_reading(("L3", "required", LINK), ("L3", "required", LINK)), LABEL)
    assert row["selector_exact"] and row["semantic"] and not row["exact"]
    assert row["selected_lines"] == 1 and row["returned_claims"] == 2


@pytest.mark.parametrize(
    "effect",
    [GENERIC, LINK | {"feedback": "nonlinear"}, LINK | {"source": "v", "target": "u"}],
)
def test_semantic_score_requires_qualifiers_and_direction(effect):
    row = score(_reading(("L3", "required", effect)), LABEL)
    assert not row["semantic"] and row["force_lines"]


def test_separate_effects_cannot_establish_a_joint_qualifier():
    nonlinear = GENERIC | {"feedback": "nonlinear"}
    joint = LINK | {"feedback": "nonlinear"}
    record = _reading(("L3", "required", LINK), ("L4", "required", nonlinear))
    label = LABEL | {
        "claims": [{"force": "required", "evidence": "L3", "relation": joint}]
    }
    assert not score(record, label)["semantic"]
    combined = _reading(("L3", "required", joint), ("L4", "required", nonlinear))
    assert score(combined, label)["semantic"]


@pytest.mark.parametrize("force", ["optional", "forbidden"])
def test_generalized_permissions_and_prohibitions_are_distinct(force):
    label = LABEL | {"claims": [{"force": force, "evidence": "L3", "relation": LINK}]}
    extra = _reading(("L3", force, LINK), ("L2", force, GENERIC))
    assert not score(extra, label)["semantic"]


def test_legacy_labels_hidden_and_compiler_issues():
    old = {
        "source": "u",
        "target": "v",
        "force": "required",
        "delay": "required",
        "evidence": "L3",
    }
    record = _reading(("L3", "required", LINK))
    row = score(record, LABEL | {"claims": [old]})
    assert row["semantic"] and row["exact"] and row["supported"]
    assert not score(record, LABEL | {"hidden": []})["semantic"]
    record["issues"].append("Unverified qualifier")
    row = score(record, LABEL)
    assert row["abstained"] and not row["semantic"] and row["selector_exact"]
    failed = score(_reading(("L3", "required", None)), LABEL)
    assert failed["abstained"] and failed["issues"] and not failed["semantic"]


def test_empty_selection_is_a_decision_only_after_a_successful_selector_call():
    label = LABEL | {"claims": []}
    record = _reading()
    row = score(record, label)
    assert row["supported"] and row["semantic"] and row["selector_exact"]
    missing = score(record, LABEL)
    assert missing["accepted"] and not missing["semantic"] and missing["wrong_accepted"]
    record["issues"].append("selection incomplete")
    row = score(record, label)
    assert row["abstained"] and not row["selector_exact"] and not row["semantic"]
    assert "selection incomplete" in row["issues"]


def test_paired_report_separates_abstentions_and_protects_fresh_cases():
    from scripts import report_selected_reader as report

    def case(group, good):
        item = {"group": group, "lines": {"L1": "<script>teaching case</script>"}}
        for size in report.SIZES:
            parsed = _reading(("L3", "required", LINK))
            if size != good:
                parsed["issues"].append("Missing <quoted> name")
            item[size] = {
                "parsed": parsed,
                "score": score(parsed, LABEL),
                "cost": {"calls": 3},
            }
        return item

    rows = {
        "a": case("mixed", "20b"),
        "b": case("fresh", "120b"),
        "c": case("fresh", "120b"),
    }
    assert report.preferred(rows) == "20b"
    assert report.counts(rows, "120b")["semantic"] == 2
    assert report.counts(rows, "120b")["review"] == 1
    assert report.counts(rows, "120b")["wrong"] == 0
    html = report.render(rows)
    assert "<script>" not in html and "&lt;quoted&gt;" in html
    assert html.count("<details>") == html.count("</details>") == 3


def test_earlier_warning_does_not_disappear_from_a_matching_reading():
    record = _reading(("L3", "required", LINK))
    record["issues"] = ["Unsupported hidden declaration"]
    result = score(record, LABEL)
    assert result["content_match"] and result["abstained"]
    assert not result["semantic"]
