"""The comparison can withhold an event, but never select on its observations."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import assess_breadth_panel as analysis
from tests.test_run_parent_breadth import _packet


def test_ledger_rejects_wrong_winner_or_false_cost(tmp_path):
    p = _packet()
    arm, _ = analysis.search._arm(tmp_path, "x", p, 6, 8000, True)
    analysis._account(arm, "6", p["pool"])
    for bad in (
        arm | {"winner": None},
        arm | {"reserved": 0},
        arm | {"retry_calls_included": 88},
        arm | {"repair_calls_included": arm["calls"] + 1},
    ):
        with pytest.raises(ValueError, match="winner or budget"):
            analysis._account(bad, "6", p["pool"])
    modified = deepcopy(arm)
    modified["stages"][0]["survivors"]["p01"] = "rank"
    with pytest.raises(ValueError, match="stage"):
        analysis._account(modified, "6", p["pool"])
    dup = deepcopy(arm)
    dup["exhaustive"]["extra"] = arm["stages"][-1]["records"]
    with pytest.raises(ValueError, match="overlaps"):
        analysis._account(dup, "6", p["pool"])
    arm["stages"][0]["survivors"]["p04"] = "invalid"
    with pytest.raises(ValueError, match="stage"):
        analysis._account(arm, "6", p["pool"])


def test_forecast_from_retained_fit_and_resume(tmp_path, monkeypatch):
    p = _packet()
    arm, _ = analysis.search._arm(tmp_path, "x", p, 2, 8000, False)
    model = analysis._export(tmp_path, p, arm)
    assert model["id"] == "p01"
    bad = deepcopy(arm)
    bad["stages"][-1]["records"]["p01"]["fit_sha256"] = "bad"
    with pytest.raises(ValueError, match="winning parent"):
        analysis._export(tmp_path, p, bad)
    omitted = [p["train"][0] | {"trajectory_id": "train_left"}]
    data = {"release": "fake"}
    case = {"data": data, "splits": {"full": [], "fold-0": ["train_left"]}}
    events = p["train"] + omitted
    models = dict.fromkeys(analysis.ARMS, model) | {"6": None}
    receipts = {
        "x/" + k: (
            models,
            "original",
            {"fold_sha256": content_hash(p["train"] if v else events), "omitted": v},
        )
        for k, v in case["splits"].items()
    }
    monkeypatch.setattr(analysis.search.engine, "_input", lambda *_: ("", events, data))
    seen = []

    def review(_path, _c, _s, _f, rows):
        seen.append(len(rows))
        return {"status": "verified"}

    monkeypatch.setattr(analysis.audit.review, "audit", review)

    def run():
        return analysis._task(tmp_path / "out", "pin", "x", case, receipts, 0.1)

    result, rows = run()
    assert result["arms"]["6"]["abstained"] == 1
    assert result["paired"]["6_minus_protected"]["lost"] == ["train_left"]
    assert result["paired"]["12_minus_2"]["unchanged"] == 1
    assert result["arms"]["2"]["passed_with_review"]
    assert len(seen) == 8 and min(seen) == len(p["train"])
    monkeypatch.setattr(analysis.audit, "_evaluate", lambda *_: pytest.fail("rescored"))
    assert run() == (result, rows)
    events[0]["targets"]["y"][2] += 1
    with pytest.raises(ValueError, match="complement"):
        run()


def test_no_omitted_assessment_on_incomplete_lock(tmp_path, monkeypatch):
    plan = sealed_write(
        tmp_path / "plan.json",
        {
            "source": {"choices": {"t/full": "x"}},
            "policy": analysis.experiment.POLICY,
            "code": {},
        },
    )
    sealed_write(
        tmp_path / "locked.json", {"plan": plan["artifact_sha256"], "choices": {}}
    )
    monkeypatch.setattr(analysis.experiment, "cohort", lambda *_: plan["source"])
    monkeypatch.setattr(analysis.experiment, "identity", lambda: {})
    monkeypatch.setattr(
        analysis.search.engine, "_input", lambda *_: pytest.fail("outcomes")
    )
    with pytest.raises(ValueError, match="incomplete"):
        analysis._verify(tmp_path, tmp_path)
