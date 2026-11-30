"""Enforce the terminal evaluation's model identity and forecast-before-score rule."""

from pathlib import Path

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import validate_t2_meal_revision_candidate as audit


def test_prepare_precedes_validation_and_requires_frozen_model(tmp_path, monkeypatch):
    source = Path(audit.fits.__file__)
    digest = audit.experiment._hash(source)
    model = sealed_write(
        tmp_path / "deployment/model.json", {"constructor_sha256": digest}
    )
    monkeypatch.setattr(audit, "MODEL", model["artifact_sha256"])
    monkeypatch.setattr(
        audit, "load_validation", lambda: pytest.fail("premature data read")
    )
    assert audit.prepare(tmp_path)["events"] == list(audit.EVENTS)
    monkeypatch.setattr(audit, "MODEL", "different")
    with pytest.raises(ValueError, match="Different frozen"):
        audit.prepare(tmp_path)


def test_hidden_targets_coverage_and_resume(tmp_path):
    class InitialOnly:
        def __getitem__(self, i):
            assert i == 0
            return 2.0

    rows = {}
    t = np.arange(80.0)
    for i, key in enumerate(audit.EVENTS):
        rows[key] = {
            "trajectory_id": key,
            "time": t,
            "targets": {"Gp": InitialOnly(), "I": InitialOnly()},
            "inputs": {
                audit.fits.MEAL: (t == 3).astype(float) * (i > 0),
                audit.fits.INFUSION: 0 * t,
            },
            "auxiliaries": {},
        }

    def predict(endpoint, row):
        assert set(row["targets"]) == {"Gp", "I"}
        assert row["targets"]["I"] == [2]
        if row["trajectory_id"] == "val_003":
            return dict.fromkeys(audit.metrics.TARGETS, -np.ones(len(t)))
        return dict.fromkeys(audit.metrics.TARGETS, 2 + t * 0.12)

    plan = sealed_write(
        tmp_path / "plan.json", {"events": list(audit.EVENTS), "model_sha256": "abc"}
    )
    endpoint = {"scales": dict.fromkeys(audit.metrics.TARGETS, 2.0)}
    with pytest.raises(FileNotFoundError):
        audit.score(tmp_path, plan, endpoint, rows)
    a = audit.predict_all(tmp_path, plan, endpoint, rows, predict)
    assert a == audit.predict_all(tmp_path, plan, endpoint, rows, predict)
    for r in rows.values():
        r["targets"] = dict.fromkeys(audit.metrics.TARGETS, 2 + t * 0.1)
    result = audit.score(tmp_path, plan, endpoint, rows)
    assert result["attempted"] == 4 and result["qualified"] == 3
    assert list(result["failures"]) == ["val_003"]
    assert result["fit_requests"] == 0
    assert not sealed_read(tmp_path / "forecasts/val_000.json").get("observed")
    assert result == audit.score(tmp_path, plan, endpoint, rows)
    (tmp_path / "forecasts/val_001.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        audit.score(tmp_path, plan, endpoint, rows)
