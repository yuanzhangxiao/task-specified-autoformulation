"""Require unchanged coefficients and verdicts on every repeated start."""

import pytest

from scripts.verification_feedback import repeat


def test_detect_changed_coefficients_evidence_and_control_flow():
    before = {
        "plan": "p",
        "artifact_sha256": "hash",
        "result": {"theta": [1.0]},
        "diagnostic": {"calls": 5},
        "assessment": None,
    }
    after = {"result": {"theta": [1.0]}, "diagnostic": {"calls": 5}, "assessment": None}
    assert all(repeat.compare(before, after).values())
    after.update(result={"theta": [1.0 + 1e-12]}, assessment={"grade": "supported"})
    assert repeat.compare(before, after) == {
        "result": False,
        "diagnostic": True,
        "assessment": False,
    }
    del after["assessment"]
    with pytest.raises(ValueError, match="structure"):
        repeat.compare(before, after)
