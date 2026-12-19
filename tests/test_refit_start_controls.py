"""Re-evaluate pooled starts without changing the protected training decision."""

import pytest

from scripts import refit_start_controls as controls
from tests.test_run_progress_fitting import _archive


def test_start_scope_preserves_failed_pair_and_rejects_changed_fixed_parameters():
    assert controls._compare({}, [], {"attempts": []}, "model") == {
        "status": "missing_clean_pair",
        "available": 0,
    }
    pooled = {
        "start": 0,
        "stage": "pooled",
        "steps": 2,
        "interval": {"reasons": []},
        "replay_reasons": [],
        "report": {"fit": {"scales": {"y": 1.0}}},
        "parameters": {"a": 1},
    }
    first = {
        "support": {"fixed": {"a": 0}},
        "attempts": [pooled, pooled | {"start": 1}],
    }
    with pytest.raises(ValueError, match="Incomparable"):
        controls._compare({}, [], first, "model")


def test_same_equation_training_audit_and_resume(tmp_path, monkeypatch):
    source, pilot, out = (tmp_path / p for p in ("source", "pilot", "review"))
    _archive(source, monkeypatch)
    controls.progress.run(source, pilot, 1)
    result = controls.audit(source, pilot, out)
    assert result["training_only"] and result["protected_excluded"] == 0
    assert result["comparable"] == result["count"] == 2
    assert result["trials"] == {"block": 0, "local_box": 2, "unrestricted": 2}
    assert result["unsupported"] == {"toy/fold-0": {"u": "unexcited"}}
    monkeypatch.setattr(controls, "_compare", lambda *args: pytest.fail("reran"))
    assert result == controls.audit(source, pilot, out)
    with pytest.raises(ValueError, match="Separate"):
        controls.audit(source, pilot, pilot)
