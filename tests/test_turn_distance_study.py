"""Fit and verify the same artificial pulse schedule with neutral labels."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.closed_response import estimate, structure
from scripts.turn_distance import study
from tests.test_closed_response_structure import TASK, solution

pytest.importorskip("casadi")


def test_consistency(tmp_path):
    rows, model = solution()
    c = structure.contracts(TASK, rows)
    metrics = estimate.quality(c, rows, model, estimate.signals(c, rows))
    seed = {
        "choices": {"protected": "m"},
        "trials": {
            "m": {"audit": {"eligible": True}, "model": model, "metrics": metrics}
        },
        "contract": c,
        "artifact_sha256": "stamp",
    }
    result = study._fit(tmp_path / "a", seed, rows, "trial")
    assert set(result["choices"].values()) == {"m"}
    assert result == study._fit(tmp_path / "a", seed, rows, "trial")
    assert (
        study.study._forecast(
            tmp_path, "a", "test", {"e": inputs(rows[0])}, content_hash(result)
        )[0]
        == "a"
    )
    with pytest.raises(ValueError):
        study._fit(tmp_path / "a", seed, rows[1:], "trial")
    broken = deepcopy(seed)
    broken["trials"]["m"]["metrics"]["nmse"] += 1
    with pytest.raises(ValueError):
        study._fit(tmp_path / "b", broken, rows, "trial")


def test_do_not_overwrite_parent(tmp_path):
    with pytest.raises(ValueError):
        study.run(tmp_path / "source", tmp_path, [])
