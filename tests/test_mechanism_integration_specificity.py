"""Controls for the information supplied to a second structural search."""

from dataclasses import asdict, replace

import pytest

from scripts.flow_verifier import language
from scripts.independent_verifier import training
from scripts.mechanism_integration import (
    broad,
    specificity,
    specificity_forecast,
    specificity_review,
)
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B


def test_channel_grammar_is_independent_of_which_rule_is_missing():
    u, y = ("u1",), ("y1", "y2")
    options = broad.hypotheses(u, y)
    assert set(options) == set(broad.hypotheses(u, y[::-1]))
    assert {q.kind for q in options} == language.PROPERTIES
    assert len(set(options)) == len(options)
    assert set(options) == {
        replace(q, role=polarity)
        for q in options
        for polarity in ("required", "forbidden")
    }
    assert language.Claim("gain_via", "u1", "y1", "y2") in options
    assert language.Claim("gain_via", "u1", "y1", "internal") in options
    assert all(q.source in u for q in options if q.kind in language.DRIVEN)


def _menu(screen):
    row = {"key": "new", "screen": screen, "cost": [1], "distance": None, "miss": [0]}
    return {
        "basis": "old",
        "options": {"new": row},
        "claims": ["hypothetical"],
        "counts": {},
        "dropped": {},
    }


def test_union_removes_penalties_and_keeps_one_screened_offer():
    menus = [_menu(None), _menu(1), _menu(0.25)]
    merged = broad.union(menus)
    assert merged == broad.union(reversed(menus))
    assert merged["claims"] == []
    assert merged["options"]["new"]["miss"] == []
    assert merged["options"]["new"]["screen"] == 0.25
    assert menus[1]["options"]["new"]["miss"] == [0]
    with pytest.raises(ValueError, match="Missing"):
        broad.union([])
    for incoherent in ({"basis": "other"}, {"claims": [1, 2]}, {"basis": "new"}):
        with pytest.raises(ValueError, match="same parent"):
            broad.union([*menus, menus[0] | incoherent])
    with pytest.raises(ValueError, match="identity"):
        broad.union([menus[0] | {"options": {"new": {"key": "something else"}}}])


def test_blind_invitations_do_not_change_with_text_or_iteration_order():
    t0, model = oscillator()
    t = training.Training.prepare(B, t0)
    theta = training.sparse_fit(t, model, 0)["theta"]
    plan = broad.generate(t, asdict(model), theta)
    assert len(plan["slots"]) == 20
    assert all(r["parent"] == "root" for r in plan["slots"].values())
    assert all(not row["miss"] for row in plan["catalog"]["options"].values())
    modified = replace(
        t, brief=replace(B, text="Conflicting statement about an instrument.")
    )
    assert plan == broad.generate(modified, asdict(model), theta, reverse=True)
    with pytest.raises(ValueError, match="Dense clean"):
        broad.generate(replace(t, noisy=True), asdict(model), theta)


def _trial(i, offset=0):
    return {
        "option": {
            "key": f"g{i // 2}",
            "model": i // 2,
            "family": "transformation",
            "parent": "root",
            "initial": [offset],
            "start": i % 2,
        },
        "result": {"loss": 1.0},
        "diagnostic": {"calls": 4},
        "assessment": {},
    }


def test_matched_structures_can_start_at_different_coefficients():
    menu = {
        "basis": "p",
        "claims": [],
        "generation": [],
        "options": {f"g{i}": {} for i in range(10)},
    }
    left = {i: _trial(i) for i in range(20)}
    right = left | {0: _trial(0, offset=1)}
    result = specificity.compare((menu, menu), (left, right))
    assert result["shared_keys"] == 10
    assert result["shared_recipes"] == 19
    assert result["menus"]["broad"]["calls"] == 80
    with pytest.raises(ValueError, match="Inconsistent"):
        specificity.compare(
            (menu, menu), (left, right | {1: _trial(1) | {"result": {}}})
        )
    with pytest.raises(ValueError, match="pairing"):
        specificity.compare((menu, menu), (left, {}))
    with pytest.raises(ValueError, match="pairing"):
        specificity.compare((menu, menu), (left, right | {0: _trial(1)}))
    with pytest.raises(ValueError, match="Unmatched"):
        specificity.compare((menu, menu | {"claims": [1]}), (left, right))


def test_cannot_verify_a_missing_or_linked_study(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        specificity.run(tmp_path, "unused", verify=True)
    (tmp_path / "specificity").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Linked"):
        specificity.run(tmp_path, "unused")


def test_adapter_pairs_the_same_tasks_and_scored_curves_only():
    assert set(specificity_forecast.CHOICES) == {
        m + "/" + a for m in ("hybrid", "algorithm") for a in ("broad", "specific")
    }
    shared = {"event": "v", "schedule": [0.2], "observed": [1]}
    one = {"k": shared | {"models": {"m/revision": 3}}}
    two = {"k": shared | {"models": {"m/specific": 3, "m/broad": 4}}}
    assert specificity_review.paired(one, two, "m", True) == {
        "v": {"specific": 3, "broad": 4}
    }
    with pytest.raises(ValueError, match="Different"):
        specificity_review.paired(one, two, "m", False)
    for k in shared:
        with pytest.raises(ValueError, match="Different"):
            specificity_review.paired(one, {"k": two["k"] | {k: "changed"}}, "m", True)
    with pytest.raises(ValueError, match="Unpaired"):
        specificity_review.paired(one, {}, "m", True)


def test_summary_counts_each_common_event_once_and_keeps_unchanged_cases():
    item = {
        "starts": 0,
        "passed": True,
        "endorsed": False,
        "events": {"v": 0.2},
        "validation": 0.2,
    }
    pair = {"comparison": None, "models": dict.fromkeys(specificity_review.ARMS, item)}
    summary = specificity_review.summary({"one": pair, "two": pair})
    assert summary["paired_events"] == summary["equal"] == 2
    assert summary["triggered"] == 0
    assert all(v["full"] == 0 and v["passes"] == 2 for v in summary["by_arm"].values())
    pair["models"]["broad"] = item | {"events": {"other": 0.2}}
    with pytest.raises(ValueError, match="interventions"):
        specificity_review.summary({"one": pair})


def test_count_explicit_starts_separately_from_solver_work():
    raw, m = oscillator()
    t = training.Training.prepare(B, raw)
    offer = {"key": m.key, "model": asdict(m), "seeds": [[0.1] * 5, None], "miss": []}
    claim = asdict(language.Claim("path", "u1", "y1", "none"))
    menu = {"options": {m.key: offer}, "claims": [claim]}
    other = {"options": {m.key: offer | {"seeds": [[0.5] * 5, None]}}, "claims": []}
    row = {
        "option": {"key": m.key, "model": asdict(m), "initial": [0.1] * 5, "start": 0},
        "diagnostic": {
            "calls": 7,
            "work": {"window": {"calls": 3}, "whole": {"calls": 4}},
        },
    }
    kwargs = (t, {"specific": menu, "broad": other}, {"specific": {"a": row}})
    out = specificity_review.workload(*kwargs)["specific"]
    assert specificity_review.same_start(row["option"], menu)
    assert not specificity_review.same_start(row["option"], other)
    assert not specificity_review.same_start(row["option"], {"options": {}})
    assert out == {
        "starts_with_supplied_initial": 1,
        "recipes_available_in_other_menu": 0,
        "starts_with_favorable_screen": 1,
        "window_calls": 3,
        "whole_calls": 4,
    }
    row["diagnostic"]["calls"] = 6
    with pytest.raises(ValueError, match="Missing optimizer"):
        specificity_review.workload(*kwargs)
    offer["miss"] = [0]
    with pytest.raises(ValueError, match="Screen differs"):
        specificity_review.workload(*kwargs)
