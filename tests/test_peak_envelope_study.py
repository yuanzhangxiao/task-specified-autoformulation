"""Exercise a synthetic decision with no supplied benchmark identifiers."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.closed_response import structure
from scripts.peak_envelope import study
from tests.test_closed_response_structure import TASK, solution

pytest.importorskip("casadi")


def test_stages_and_changed_input(tmp_path, monkeypatch):
    rows, model = solution()
    parent = deepcopy(model)
    parent["coefficients"]["opposition"] *= 0.88
    parent["coefficients"]["lag_rate"] *= 1.3
    c = structure.contracts(TASK, rows)
    seed = {
        "contract": c,
        "choices": {"protected": "m"},
        "trials": {"m": {"model": parent}},
        "artifact_sha256": "start",
    }
    monkeypatch.setattr(study.revision, "SCHEDULE", ((1, 4), (2, 3)))
    d = study.fit(tmp_path / "a", seed, rows)
    again = study.fit(tmp_path / "a", seed, rows)
    assert again == d
    assert set(d["reviews"]) == {"levels", "matched", "peaks"}
    label, digest = study._forecast(
        tmp_path, "a", "scope", {"example": inputs(rows[0])}, content_hash(d)
    )
    assert label == "a" and len(digest) == 64
    with pytest.raises(ValueError):
        study._forecast(tmp_path, "a", "scope", {}, "wrong")
    with pytest.raises(ValueError):
        study.fit(tmp_path / "a", seed, rows[:-1])
