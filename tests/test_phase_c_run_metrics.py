"""All-event fitting errors are descriptive and keep hard or undefined cases."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.phase_c_run import evidence, metrics
from tests.test_graph_release_contrasts import _events


def test_error_with_one_numerical_fallback_and_changed_order():
    r = _events()
    data = evidence.constraints("Predict y. Use observed initial values.", r)
    methods = ["main", "persistence"]
    rec = {
        "artifact_sha256": "digest",
        "models": {"main": "m", "persistence": "p"},
        "order": methods,
        "events": [e["trajectory_id"] for e in r],
        "reviews": {"main": {}},
        "choices": {"initial": {"route": "warning"}},
        "public": data["public"],
    }
    logs = []
    for j, event in enumerate(r):
        ideal = {"status": "forecast", "predicted": event["targets"], "warnings": []}
        logs.append(
            {
                "attempts": {
                    "main": ideal if not j else {"status": "failed", "reason": "a"},
                    "persistence": ideal,
                },
                "method": methods[j],
                "model": "mp"[j],
                "design": content_hash(inputs(event)),
            }
        )
    issued = {"decision": "digest", "records": logs}
    comparison = metrics.compare(r, issued, rec, data)
    assert comparison["reported"]["mean"] == 0 and comparison["fallbacks"] == 1
    assert comparison["alternatives"]["main"]["mean"] is None
    bad = deepcopy(issued)
    bad["records"][0]["method"] = "persistence"
    with pytest.raises(ValueError):
        metrics.compare(r, bad, rec, data)


def test_flat_output_and_event_denominators():
    r = _events()
    for a in r:
        a["targets"] = {"y": [0.0, 0.0, 0.0, 0.0]}
    proof = evidence.constraints("Predict y. Use observed initial values.", r)
    attempts = [
        {"status": "forecast", "predicted": a["targets"], "warnings": []} for a in r
    ]
    result = metrics.review(r, attempts, proof, {"artifact_sha256": "key"})
    assert result["mean"] is None and not result["scored"] and result["failed"] == 0
    assert result["features"]["status"] == "constant_output"
    with pytest.raises(ValueError):
        metrics.suite({})
