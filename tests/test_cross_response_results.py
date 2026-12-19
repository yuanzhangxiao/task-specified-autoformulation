"""Descriptive analysis must preserve failures, pairing and the original denominator."""

import pytest

from scripts.cross_response.results import _matched, _paired


def _event(i, value):
    return {
        "fold": "fold-0",
        "event": f"x{i}",
        "nmse": value,
        "status": "failed" if value is None else "forecast",
    }


def test_lost_omission_is_not_counted_as_improvement():
    source = [_event(0, 2.0), _event(1, 0.2), _event(2, 0.05)]
    out = _matched(source, [_event(0, None), _event(1, 0.1), _event(2, 0.05)])
    assert out["before_matched"] == pytest.approx(0.125)
    assert out["after_matched"] == pytest.approx(0.075)
    assert (out["matched"], out["missing"], out["improved"]) == (2, 1, 1)
    assert out["mean"] is None
    assert _matched(source, source)["mean"] == 0.75
    assert _matched([], [])["mean"] is None
    with pytest.raises(ValueError, match="Mismatched"):
        _matched(source, source[::-1])
    with pytest.raises(ValueError):
        _matched(source, source[:2])


def test_absent_contrast_is_not_a_success():
    def record(items):
        pairs = [
            {
                "driver": "flow",
                "on": "a",
                "off": "b",
                "target": y,
                "informative": True,
                "adequate": q,
                "resolved": q,
            }
            for y, q in items
        ]
        return {"checks": {"fold-0": {"pairs": pairs}}}

    x = _paired(
        record([("p", True), ("q", True), ("r", False)]),
        record([("q", False), ("r", True)]),
    )
    assert x["matched"] == 2 and x["unmatched"] == 1
    assert x["new"] == x["lost"] == 1
