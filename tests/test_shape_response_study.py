"""Check protected decisions, control of held outcomes, and fallback scoring."""

from copy import deepcopy

import pytest

from scripts.shape_response import measure, revision, study
from tests.test_shape_response_landmarks import group


def test_reuse_is_bound_to_model_and_training_data(tmp_path):
    rows = group()
    out = tmp_path / "run"
    raw = revision.fit(out, None, rows)
    assert raw["reason"] == "no_interpreted_parent"
    assert raw == revision.fit(out, None, rows)
    assert study.attempts(raw, {}) == {}
    revision.check(raw)
    with pytest.raises(ValueError, match="Unverified"):
        revision.check(raw | {"status": "revised"})
    with pytest.raises(ValueError, match="earlier"):
        revision.forecast(raw, [])
    rows[1]["targets"]["out"][2] += 1.0
    with pytest.raises(ValueError):
        revision.fit(out, None, rows)


def test_declared_scope_and_driver_uniqueness_precede_numeric_fitting():
    rows = group()
    model = {"scope": {"basis": "parsed", "permitted": {"out": ["out"]}}}
    assert revision.screen(model, rows)["reason"] == "route_restricted"
    extra = deepcopy(rows)
    for i, r in enumerate(extra):
        r["inputs"]["other"] = r["inputs"].pop("pulse")
        r["inputs"]["pulse"] = [0] * 7
        r["trajectory_id"] = f"extra_{i}"
    for r in rows:
        r["inputs"]["other"] = [0] * 7
    assert revision.screen(model, rows + extra)["reason"] == "multiple_eligible_drivers"


def test_failed_repair_keeps_forecast_and_denominator_in_shape_score():
    row = group()[1]
    old = {
        "method": "foo",
        "attempts": {
            "foo": {"predicted": row["targets"], "status": "forecast", "warnings": []}
        },
    }
    source = {"onset": 0}
    a = measure.compare(
        row, {"out": 1.0}, old, {"selected": {"status": "failed"}}, source
    )
    assert not a["changed"]
    assert a["failed"] == ["selected"]

    def summary(peaks):
        return measure.summary([a], peaks=peaks)["selected"]

    assert summary(False)["peaks"] == {}
    assert summary(True)["peaks"]["0.02"]["out"]["counts_match"] == 1
    assert (summary(True)["mean"], summary(True)["total"], summary(True)["issued"]) == (
        0.0,
        1,
        0,
    )
