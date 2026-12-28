import json

import pytest

from scripts.verification_feedback import report


def test_data_cannot_terminate_the_script_element():
    payload = {"example": "</script><img onerror=alert(1)>&"}
    string = report.safe(payload)
    assert "<" not in string and ">" not in string and "&" not in string
    assert json.loads(string) == payload
    with pytest.raises(ValueError):
        report.safe([float("nan")])


def test_local_page_and_smoke_mode_are_distinct():
    plain = report.html({"label": "@DATA@ <x>"})
    test = report.html({}, test=True)
    assert "ALL TESTS PASSED" in test and "ALL TESTS PASSED" not in plain
    assert "<x>" not in plain and "@DATA@" in plain
    assert "<script src" not in plain and "http://" not in plain
    assert all(k not in plain for k in ("@CSS@", "@JS@", "@SMOKE@"))


def test_count_lost_responses_per_charged_attempt_even_for_repeated_claims():
    item = {
        "panel": "joint",
        "system": "S",
        "parent": "p",
        "method": "feedback",
        "slot": "new-01-1",
        "protected": True,
    }
    loss = item | {"lost_returns": 3}
    row = item | {"passes": True, "competitive": False}
    aud = {
        "findings": [
            loss,
            loss,
            loss | {"slot": "new-02-1", "protected": False},
            loss | {"method": "guard"},
        ],
        "attempts": [row, row | {"method": "guard"}],
    }
    assert report.response_losses(aud) == {"count": 1, "passing": 1, "competitive": 0}
    with pytest.raises(ValueError, match="Unmatched"):
        report.response_losses(aud | {"attempts": []})


def test_report_declines_unrelated_scoring_results(tmp_path, monkeypatch):
    index = {"lock": "sha"}
    monkeypatch.setattr(report.review, "read", lambda *_: (index, {}, {}))
    files = {
        "fits.json": {"original": "a", "corrected": "b"},
        "lock.json": {"selection": "fit", "supplement": "extra"},
        "index.json": {"fit": "other", "control": "extra"},
    }
    monkeypatch.setattr(report.ids, "read", lambda file, _: files[file.name])
    with pytest.raises(ValueError, match="Unpaired"):
        report.prior_results(tmp_path, index, (tmp_path, "old", "pair"))


def test_unresolved_path_is_not_described_as_a_witness():
    path = {"actor": "z", "path": ["x", "z", "x"], "legs": ["+", "-"]}
    before = report.why({"evidence": {"alternatives": [path, path]}})
    assert before == ["Candidate route x → z → x with signs + then -."]
    after = report.why({"evidence": {"witness": path}})
    assert after == ["Witness route x → z → x with signs + then -."]
    assert report.why({"evidence": {"reproduced": 3, "matched": 6}}) == [
        "Matched return directions on 3 of 6 pairs."
    ]
    assert not report.why({"status": "unresolved"})


def test_join_preserves_separate_anchors_and_rejects_unmatched_comparisons():
    case = {
        "panel": "P",
        "system": "S",
        "parent": "q",
        "before": {"grade": "conflicting", "loss": 1.2},
        "details": {"arm": {}},
    }
    a = {
        "panel": "P",
        "system": "S",
        "parent": "q",
        "method": "arm",
        "starting_grade": "conflicting",
        "parent_loss": "1.2",
        "choice": "input",
        "selected_grade": "conflicting",
        "selected_loss": "1.2",
    }
    b = a | {"panel": "other", "choice": "new-00-0", "selected_grade": "supported"}
    examples = {"x": case, "y": case | {"panel": "other"}}
    joined = report.singles([b, a], examples)
    assert joined["x"]["arm"]["grade"] == "conflicting"
    assert joined["y"]["arm"]["grade"] == "supported"
    for rows in ([a, a], [a], [b, a | {"parent_loss": "2.3"}]):
        with pytest.raises(ValueError):
            report.singles(rows, examples)
