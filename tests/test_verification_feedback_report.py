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
