"""No aggregate decision may contradict a stronger mathematical claim."""

from copy import deepcopy

import pytest

from scripts.mechanism_effects import evidence, verify
from tests.test_mechanism_effects_questions import pair


def test_analysis_rejects_an_unbound_port_or_mixed_review():
    p = pair()
    p["measurements"]["free"] = {}
    dataset = {"pairs": [p], "endpoint": "rate"}
    q = {"source": "u", "target": "y", "series": {"bypass": [0.0]}, "certificates": {}}
    part = {"status": "computed", "rows": [q]}
    joined = evidence.join(dataset, part)
    assert "series" not in joined[0]["decomposition"]
    assert joined[0]["bounds"]["local"]["bound"] == "zero"
    with pytest.raises(ValueError):
        evidence.join(dataset, part | {"rows": []})
    with pytest.raises(ValueError):
        evidence.join({"pairs": []}, part)
    with pytest.raises(ValueError):
        evidence.assert_scope([{"a": {"1": 1}}], set())


def test_keep_initial_response_distinct_from_future_observations():
    raw = {
        "trace": {
            "sizes": [3, 2],
            "rows": [{"source": "u", "target": "y", "series": {}}],
        }
    }
    data = {"rows": [{"source": "u", "target": "y", "series": {"return": [1, 2, 3]}}]}
    events = [{"time": [0, 1, 2]}, {"time": [0, 1]}]
    result = evidence._attach(deepcopy(raw), data, events)
    assert result["rows"][0]["series"]["return"] == [0, 1, 2, 0, 3]
    with pytest.raises(ValueError):
        evidence._attach(raw, data, events[:1])
    data["rows"][0]["series"]["return"].append(4)
    with pytest.raises(ValueError):
        evidence._attach(raw, data, events)


def test_proof_and_mesh_must_be_compared():
    def run(proof, grid):
        evidence.check_evidence([{}, {"effect": {"analytic": proof, "grid": grid}}])

    run("open", "one_sign")
    run("proved", "no_signal")
    with pytest.raises(ValueError):
        run("proved", "opposite")
    with pytest.raises(ValueError):
        run("ruled_out", "one_sign")


def test_independent_verifier_checks_original_matrix_and_answer():
    assert verify.moments({"D": [[-1, 0], [1, -1]], "b": [1, 0], "c": [0, 1]}) == [
        0,
        1,
        -2,
        3,
    ]
    with pytest.raises(ValueError):
        verify.moments({"D": [], "b": [0], "c": []})
    entry = {
        "input": {"D": [[1]], "b": [1], "c": [1], "id": "A"},
        "answer": {},
        "estimate": {"case": "A", "certificate": {"moments": ["0", "0"]}},
    }
    with pytest.raises(ValueError, match="moment"):
        verify.control_totals([entry])
