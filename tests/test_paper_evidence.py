"""The paper tables count claims, cases and numerical panels separately."""

import pytest

from scripts.paper_evidence import evidence


def test_prompt_matching_does_not_double_count_panels():
    rows = [
        {"variant": "a", "panel": "p", "test_nmse": 0.2},
        {"variant": "b", "panel": "p", "test_nmse": 0.1},
        {"variant": "c", "panel": "q", "test_nmse": 0.7},
    ]
    docs = {"a": "s1", "b": "s2", "c": "s3"}
    plans = {"p1": {"a": "s1", "c": "old"}, "p2": {"a": "s1", "d": "s3"}}
    record = evidence.coverage(rows, docs, plans)
    assert record["matched"] == 1
    assert record["matches"] == {"a": ["p1", "p2"], "b": [], "c": []}
    assert record["panels"] == ["p"] and record["outside"] == 1
    assert record["outside_share"] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        evidence.coverage(rows + rows[:1], docs, plans)


def test_incorrect_memory_claim_is_separate_from_effect_error():
    cases = [{"label": a, "rule": b} for a, b in zip("NNCCHHH", "0121012", strict=True)]
    result = evidence.blind_counts(cases, "rule")
    assert result["false_ban"] == 1 and result["truth_lost"] == 2
    assert result["effects"] == 4 and result["memory"] == 1 and result["one_left"] == 2
    assert result["matrix"] == [[1, 1, 0], [0, 1, 1], [1, 1, 1]]
    for bad in [{"label": "NH", "rule": "0"}, {"label": "C", "rule": "3"}]:
        with pytest.raises(ValueError):
            evidence.blind_counts([bad], "rule")


def test_unverified_device_outputs_cannot_enter_paper(tmp_path):
    (tmp_path / "device.json").write_text('{"report":true}')
    with pytest.raises(ValueError):
        evidence.device_inputs(tmp_path)
