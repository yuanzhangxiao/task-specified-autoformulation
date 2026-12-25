"""The presentation layer reads numeric evidence only and needs no network."""

import pytest

from scripts.probability_challenge import report


def test_parse_only_evaluation_fields():
    header = (
        "regime,class,depth,joint_depth,reserve_depth,"
        "p_effect,joint_effect,p_history,joint_history\n"
    )
    assert report._rows(header + "step,H,1,2,2,0.55,1,,.96\n") == [
        [5, 2, 1, 2, 2, 0.55, 1, None, 0.96]
    ]
    with pytest.raises(ValueError):
        report._rows(header + "pulse,N,1,1,1,nan,1,1,1")
    with pytest.raises(ValueError):
        report._rows(header + "pulse,N,1,1,3,0,0,0,0")
    assert "<" not in report._js({"value": "</script>"})
    with pytest.raises(ValueError):
        report._js({"score": float("nan")})


def test_single_local_payload():
    page = report.TEMPLATE.read_text()
    assert page.count("__DATA__") == 1
    assert "<script src" not in page and "fetch(" not in page
    assert 'type="range"' in page
    assert "eval(" not in page
