"""External reviewers should be given neither policy labels nor scores."""

import json
from dataclasses import asdict

import pytest

from scripts.process_evidence import coordinates, review
from tests.test_process_evidence_coordinates import varying


def test_readout_export_has_no_diagnostics_and_reconstructs_both_denominators():
    b, _, d = varying()
    s = coordinates.Link("odds", "ratio", "mixed", 1.0, "u1", "y1")
    row = {
        "option": {"arm": "a_private_name", "readout": asdict(s)},
        "result": {"theta": [0.2, 1.0, -0.3, 0.4, 0.9, 0.18, 0.05], "loss": 9823.345},
    }
    code, doc = review.anonymous(b, d.info, row)
    raw = json.dumps(doc)
    assert "a_private_name" not in raw and "9823" not in raw
    lines = doc["render"]["equations"]
    assert "0.4" in lines[1] and "1.3" in lines[1] and "0.18" in lines[0]
    assert "1.05" in lines[2] and "g(u1(0))" in lines[-1]
    row["option"]["arm"] = "other"
    assert code == review.anonymous(b, d.info, row)[0]
    row["result"]["theta"][1] = -1.0
    with pytest.raises(ValueError):
        review.anonymous(b, d.info, row)
