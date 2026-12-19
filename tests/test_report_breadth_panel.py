"""Aggregate separate workloads without recycling receipts as extra budget."""

from scripts import report_breadth_panel as report
from tests.test_run_parent_breadth import _packet


def test_failed_coarse_replay_can_be_resolved_at_the_next_grid():
    trial = {"stage": "pooled", "calls": 5, "failures": 5, "stop": "solver_limit"}
    fit = {
        "starts": [{}, {}],
        "attempts": [
            trial | {"start": 0},
            trial | {"start": 1},
            trial | {"start": 0, "report": {}, "failures": 0, "stop": "budget"},
        ],
    }
    assert report.symptoms(fit) == {
        "budget_stages": ["pooled"],
        "protected_violations": {},
        "missing_pooled_replay": [1],
        "all_pooled_calls_failed": [1],
    }


def test_guard_separates_no_evidence_from_preservation_and_regression():
    from tests.test_report_revision_comparison import _case

    c = _case()
    key = "6_minus_2"
    pair = c["paired"]["revision_minus_control"]
    case = {
        "arms": {"2": c["arms"]["control"], "6": c["arms"]["revision"]},
        "paired": {key: pair},
    }
    assert report.guard(case, key)["status"] == "preserved"
    pair["per_target_delta_nmse"]["signal"] = 1e-8
    assert report.guard(case, key) == {
        "status": "regression",
        "reasons": ["target/signal"],
    }
    pair["paired"] = 0
    assert report.guard(case, key)["status"] == "no_forecasts"
    pair["lost"] = ["train_001"]
    assert report.guard(case, key)["status"] == "different_coverage_or_failure"


def test_work_summary_and_timing_include_only_invoked_search(tmp_path):
    width = "6"
    arm, duration = report.panel.search._arm(tmp_path, "x", _packet(2), 6, 8000, True)
    record = {"arms": {width: arm}, "blockers": {}}
    wall = {width: duration}
    summary = report.summarize([(record, wall)], width)
    assert summary["cost"]["calls"] == arm["calls"]
    assert summary["decisions"]["supported"] == 1
    assert summary["cost"]["shortfall"] == 4
    assert report.control(record, wall)["extra_search_calls"] == 0
    assert report.control(record, wall)["retained"]
    before = summary["cost"]["search_seconds"]
    wall[width]["control"]["extra"] = 1000
    assert report.summarize([(record, wall)], width)["cost"]["search_seconds"] == before
    wall[width]["first"]["p01"] = None
    assert "search_seconds" not in report.summarize([(record, wall)], width)["cost"]


def test_blocked_schedule_kept_in_totals(tmp_path):
    packet = _packet()
    packet["pool"][0]["variants"] = []
    arm, times = report.panel.search._arm(tmp_path, "empty", packet, 2, 8000, False)
    row = report.summarize(
        [({"arms": {"2": arm}, "blockers": {"u": "absent"}}, {"2": times})], "2"
    )
    assert row["cost"]["scheduled"] == 8000
    assert row["cost"]["scheduled_with_evidence"] == 0
    assert row["cost"]["calls"] == 0
    assert row["decisions"]["unavailable_schedule"] == 1
    assert row["decisions"]["failed_admission"] == 0


def test_original_parent_displaced_versus_unconfirmed(tmp_path):
    import pytest

    arms = {
        w: report.panel.search._arm(
            tmp_path, "retention", _packet(2), int(w), 8000, False
        )[0]
        for w in ("2", "6")
    }
    group = [({"arms": arms}, {})]
    assert report.retention(group, "6")["winner_eligible"] == 1
    finals = arms["6"]["stages"][-1]["records"]
    key = arms["2"]["winner"]
    finals[key]["routing"]["numerical_agreement"] = False
    finals[key]["eligible"] = False
    transitions = report.retention(group, "6")
    assert transitions["agreed_to_unconfirmed"] == transitions["winner_ineligible"] == 1
    del finals[key]
    assert report.retention(group, "6")["winner_screened_out"] == 1
    arms["6"]["evaluated"][key]["repair"] = True
    with pytest.raises(ValueError, match="identity"):
        report.retention(group, "6")


def test_warning_audit_does_not_promote_or_waive_extra_guards(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_write

    arm = {
        "winner": None,
        "stages": [{"records": {"p01": {"admission": ["review_equations"]}}}],
    }
    packet = _packet()
    sealed_write(tmp_path / "pool.json", {"result": packet})
    record = {"arms": {"2": arm}}

    def terminal(*_):
        return {}, {
            "decision": {
                "action": "review_equations",
                "reasons": [report.original.POLICY["warning"]],
            },
            "numerical_agreement": True,
            "nmse": 0.001,
        }

    monkeypatch.setattr(report.panel, "terminal", terminal)
    monkeypatch.setattr(report.original, "check", lambda *_: [])
    monkeypatch.setattr(
        report.panel.search.gates, "_checks", lambda *_: {"violations": ["timing"]}
    )
    data = report.warning_audit(tmp_path, record)
    assert data["2"]["p01"]["violations"] == ["timing"]
    assert arm["winner"] is None
    arm["stages"][-1]["records"]["p01"]["admission"] = ["continue_fit"]
    assert report.warning_audit(tmp_path, record) == {}
