"""Fixed-score stopping replay preserves qualifications and event separation."""

import pytest

from scripts import replay_forecast_stopping_transfer as replay


def panel(extended, simple):
    return {
        "candidates": {
            name: {
                "raw_selection_loss": val,
                "selection_loss": val,
                "certified_reject": False,
            }
            for name, val in (("extended", extended), ("simple", simple))
        }
    }


def test_exact_score_and_fit_failure_fallback_and_endpoint_qualification():
    p = panel(0.001, 0.0005)
    assert replay.choose(p, "forecast", True) == {
        "fits": ["extended"],
        "model": "extended",
    }
    assert replay.choose(p, "forecast", False)["model"] == "simple"
    p["candidates"]["extended"]["selection_loss"] = None
    assert replay.choose(p, "1mm", True) == {
        "fits": ["extended", "simple"],
        "model": "simple",
    }
    p["candidates"]["extended"]["certified_reject"] = True
    assert replay.choose(p, "1mm", True) == {"fits": ["simple"], "model": "simple"}
    assert replay.choose(panel(None, 0.02), "forecast", True)["model"] == "simple"
    assert replay.choose(panel(None, None), "forecast", True)["model"] is None
    assert replay.choose(panel(2.0, 2.0), "forecast", True)["model"] == "simple"


def test_rotations_require_disjoint_assessment_for_the_same_fit():
    data = {
        "candidates": {
            "extended": {
                "fit_receipt": "endpoint",
                "raw_selection_loss": 0.01,
                "selection_receipts": ["curve"],
            }
        },
        "fit_ids": [str(i) for i in range(8)],
        "selection_ids": ["a", "b", "c", "d"],
    }
    peer = dict(data, selection_ids=["e", "f", "g", "h"])
    assert replay._internal(data, peer, "extended")["nmse"] == 0.01
    with pytest.raises(ValueError, match="disjoint"):
        replay._internal(data, data, "extended")
    changed = {
        "extended": {**peer["candidates"]["extended"], "fit_receipt": "different"}
    }
    with pytest.raises(ValueError, match="endpoint"):
        replay._internal(data, dict(peer, candidates=changed), "extended")


def test_unavailable_forecasts_are_counted_separately_from_model_returns():
    with_score = {"fits": ["extended"], "model": "extended", "forecast": {"nmse": 0.01}}
    no_score = dict(with_score, forecast={"nmse": None})
    skipped = {"fits": ["extended", "simple"], "model": None}
    rows = [
        {"fit_all": rec, "score_001": rec} for rec in (with_score, no_score, skipped)
    ]
    s = replay.summarize(rows)
    assert (s["episodes"], s["returned"], s["paired_assessed"]) == (3, 2, 1)
    assert s["mean_nmse_on_paired"] == {"score_001": 0.01, "fit_all": 0.01}
