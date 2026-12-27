"""Score a tracer for the wrong measured node as a miss."""

from dataclasses import replace

import pytest

from scripts.mechanism_scope import previous, reading
from scripts.mechanism_scope import questions as q
from tests.test_process_evidence_campaign import answer


def test_endpoint_and_prespecified_scope():
    r = reading.Question(
        "blind",
        "o",
        "",
        {"u1": "x", "y1": "a", "y2": "b"},
        "flywheel",
        q.Probe("u1", "y1", "upstream"),
    )
    assert previous.supported(r.probe)
    assert not previous.supported(q.Probe("u1", "y2", "exclusive_relay"))
    assert not previous.supported(q.Probe("y1", "y2", "adaptation"))
    data = answer(upstream="no") | {"y2": answer(upstream="yes")["y1"]}
    rows = [{"seed": s, "status": "parsed", "answer": data} for s in q.SEEDS]
    assert previous.binary(r, "original", rows) == "allowed"
    assert (
        previous.binary(
            replace(r, probe=q.Probe("u1", "y2", "upstream")), "original", rows
        )
        == "required"
    )
    with pytest.raises(ValueError):
        previous.binary(r, "unknown", rows)
    assert (
        previous.binary(
            r, "omission", [{"seed": s, "status": "unfinished"} for s in q.SEEDS]
        )
        == "unclear"
    )
