"""An isolated training discrepancy can justify a refit without a global edit."""

from types import SimpleNamespace

import pytest

from scripts import assess_local_peak as assess
from scripts import probe_local_peak as pilot
from tests.test_recovery_peak_timing import _event, _score


def _prior():
    baseline = _score(_event(0, error=0), _event(1, grams=150))
    return {
        "fit": {"parameters": "original", "rk4_substeps": 8},
        "fit_ids": ["train_0", "train_1"],
        "feedback": {
            "stable": True,
            "eligible_for_peak_review": False,
            "early_doses": ["150.000000g"],
        },
        "branches": [{"timing": baseline}, {"timing": baseline}],
    }


def test_extra_loss_only_targets_repeated_local_mismatch():
    old = _prior()
    block = pilot.localized(old)
    assert list(block["groups"]) == ["150.000000g"]
    assert len(block["events"]) == len(old["branches"][0]["timing"]["groups"]) == 2
    old["branches"][1]["timing"] = _score(_event(0), _event(1, grams=150, error=0))
    with pytest.raises(ValueError, match="disagree"):
        pilot.localized(old)
    old["feedback"]["stable"] = False
    with pytest.raises(ValueError, match="stable"):
        pilot.localized(old)


@pytest.mark.parametrize(
    "other_error,regression,settled,supported",
    [
        (0, False, True, True),
        (15, False, True, False),
        (0, True, True, False),
        (0, False, False, False),
    ],
)
def test_correcting_one_peak_requires_preserving_other_events_and_both_stops(
    monkeypatch, other_error, regression, settled, supported
):
    a, b = _event(0, error=0), _event(1, grams=150)
    rows = [a[0], b[0]]

    def replay(point):
        if point["parameters"] == "original":
            return None, {"curves": [a[1], b[1]]}
        return None, {
            "nmse": 0.01,
            "curves": [
                _event(0, error=other_error)[1],
                _event(1, grams=150, error=0)[1],
            ],
        }

    def arm(obj, item, policy, runs, reference):
        good = runs[0][0] == "first"
        return {
            "attempts": [
                {
                    "terminal_matches": good or settled,
                    "training_nmse": 0.01,
                    "stop": "ok",
                }
            ],
            "fit": {"parameters": "new"},
            "passed": True,
            "reasons": [],
            "metrics": {
                "adequate": True,
                "by_event": {
                    "train_0": 0.01 if regression and not good else 0.0,
                    "train_1": 0.0,
                },
            },
        }

    engine = SimpleNamespace(
        scales={"I": 1}, replay=replay, set_resolution=lambda m: None
    )
    monkeypatch.setattr(
        pilot.source.runner.search, "prepare", lambda *a: SimpleNamespace(engine=engine)
    )
    monkeypatch.setattr(assess.qualification, "_arm", arm)
    inputs = ({}, {}, rows)
    result = assess._review(inputs, _prior(), {"retained": "first", "slower": "second"})
    assert result["supported"] == supported
    assert result["branches"]["slower"]["peak_times"] == {"train_1": 60}
    with pytest.raises(ValueError, match="training events"):
        assess._review(({}, {}, rows[::-1]), _prior(), {})


def test_assessment_rejects_different_solver_record(tmp_path):
    pilot.sealed_write(
        tmp_path / "runs" / "a-retained-0.1.json",
        {"result": {}, "upstream": "old"},
    )
    search = {"plan": "new", "runs": {"a-retained-0.1": pilot.content_hash({})}}
    with pytest.raises(ValueError, match="search result"):
        assess._job((tmp_path, {"search": search}, "a", 0.1, None, None))
