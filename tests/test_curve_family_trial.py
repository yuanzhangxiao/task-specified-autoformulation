"""Group-aware metrics and fail-closed assembly of the three family studies."""

import json
from copy import deepcopy

import pytest

from scripts.curve_families import trial


def arm(cost):
    return {
        "nmse": cost,
        "nmse16": cost,
        "screened": 100,
        "solves": 6,
        "calls": 100,
        "unknown_calls": 0,
    }


def example():
    items = {}
    for label, panel, action, loss in (
        ("a", "p", "ask", 0.2),
        ("b", "p", "starter", 0.5),
        ("c", "q", "keep", 1.6),
    ):
        items[label] = {
            "panel": panel,
            "action": action,
            "arms": {
                "small": arm(1.0),
                "three_shapes": arm(0.9),
                "wide": arm(0.5),
                "proposed": arm(loss),
                "combined": arm(0.5 + 1e-12),
                "arity": arm(0.8),
            },
        }
    return items


def test_screen_accounts_for_both_missed_gains_and_avoided_losses():
    data = trial.contrasts(example())
    assert data["means"]["on_request"]["nmse"] == pytest.approx(2.2 / 3)
    assert data["means"]["on_request"]["panel_nmse"] == pytest.approx(0.8)
    assert data["means"]["on_request"]["solves"] == 18
    always, _, _, wide, gate, _ = data["comparisons"]
    assert always["better"] == ["a", "b"] and always["worse"] == ["c"]
    assert always["gain"] == pytest.approx(0.7 / 3)
    assert always["panel_gain"] == pytest.approx(0.025)
    assert wide["tied"] == 3
    assert gate["better"] == ["c"] and gate["worse"] == ["b"] and gate["tied"] == 1


def test_sign_changes_with_resolution_and_bad_scores_are_visible():
    rows = example()
    rows["b"]["arms"]["proposed"]["nmse16"] = 2.0
    assert trial.paired(rows, "proposed", "small")["mesh_sensitive"] == ["b"]
    rows["a"]["arms"]["small"]["nmse"] = float("nan")
    with pytest.raises(ValueError, match="Invalid score"):
        trial.paired(rows, "proposed", "small")


def test_skipped_cases_cannot_turn_into_successful_intervention_repairs():
    assert trial._single({}, []) == {"status": "no trial"}
    choice = {"passed": True, "binding": {}, "attempts": [], "loss": 0.09}
    receipt = {"nmse": 0.09, "pairs": [{"mandatory": True}, {"mandatory": False}]}
    checked = trial._single(choice, [receipt])
    assert checked["protected"] == [{"mandatory": True}]
    for wrong in ([], [receipt, receipt], [receipt | {"nmse": 0.1}]):
        with pytest.raises(ValueError, match="response replay"):
            trial._single(choice, wrong)


def test_invalid_receipts_remain_in_the_denominator_without_inventing_costs():
    failed = {"forms": [], "provider": {"status": "invalid"}}
    ok = {
        "forms": ["X"],
        "provider": {"status": "valid", "usage": {"total_tokens": 27}},
    }
    stats = trial.coverage([ok, failed])
    assert stats["requests"] == 2 and stats["valid"] == stats["usable"] == 1
    assert stats["unknown"] == 1 and stats["tokens"] == 27
    failed["provider"]["usage"] = None
    assert trial.coverage([failed])["unknown"] == 1


def test_report_never_renders_model_strings_as_code():
    data = {"idea": "</script><img src=missing>", "tokens": 12}
    text = trial.render(data)
    assert data["idea"] not in text and "__TRIAL_JSON__" not in text
    encoded = text.split('id="facts">', 1)[1].split("</script>", 1)[0]
    assert json.loads(encoded) == data


def test_schedule_report_requires_the_same_calls_and_measurements(
    monkeypatch, tmp_path
):
    from scripts.curve_families import information, replicate

    study = {
        "simulated": {"rows": {"demo": {"idea": {"forms": ["X"]}}}},
        "scalar": {"rows": {"e00": {}}},
    }
    monkeypatch.setattr(replicate, "_ideas", lambda _: {})
    with pytest.raises(ValueError, match="Different proposals"):
        trial.transfer(tmp_path, tmp_path, study)
    monkeypatch.setattr(replicate, "_ideas", lambda _: {"demo": {"forms": ["X"]}})
    monkeypatch.setattr(
        replicate,
        "score",
        lambda *_: {
            "artifact_sha256": "first",
            "draws": {},
            "cases": {},
        },
    )
    record = {"artifact_sha256": "second", "tasks": {}}
    monkeypatch.setattr(information, "study", lambda *_: record)
    with pytest.raises(ValueError, match="Different measured outputs"):
        trial.transfer(tmp_path, tmp_path, study)
    record["tasks"]["e00"] = {}
    assert trial.transfer(tmp_path, tmp_path, study)["receipts"] == ["first", "second"]


def test_mixed_arms_report_rejections_and_require_response_preservation():
    first = {"directions": 7, "index": None}
    second = {"examined": 21, "attempts": [], "selected": None}
    item = {"status": "checked", "base": 1, "one": first, "two": second}
    assert trial.unpack(item)["status"] == "no direction"
    second["attempts"].append({"status": "response regression", "preserved": False})
    assert trial.unpack(item)["status"] == "rejected"
    second["selected"] = 0
    with pytest.raises(ValueError, match="Unverified"):
        trial.unpack(item)
    with pytest.raises(ValueError, match="different rule"):
        trial.unpack(item | {"two": None})
    second["best"] = {"bindings": [{}, {}]}
    second["attempts"][0].update(
        {
            "status": "eligible for refit",
            "preserved": True,
            "protected": [{}],
            "first": {"value": 1},
            "change": {"value": 2},
            "audit": {"nmse": 0.8},
        }
    )
    assert trial.unpack(item)["edits"] == [{"value": 1}, {"value": 2}]


def test_coupled_requires_the_exact_preselected_cases_and_protected_baselines(
    monkeypatch, tmp_path
):
    def record(key, tasks):
        return {"artifact_sha256": key, "tasks": tasks}

    controlled = record("sc", {"a": {"locations": ["u"], "action": "ask"}})
    ideas = {"a": {"location": "u", "forms": ["X"]}}
    results = {
        "source": (record("source", {}), {}),
        "locations": (record("trials", {}), {"screen": "sc"}),
    }
    for proposed, a, b, c, d in (
        ({}, "audit", "response", "protected", "tandem"),
        (
            ideas,
            "proposed",
            "proposed-response",
            "proposed-protected",
            "proposed-pairs",
        ),
    ):
        results[a] = (
            record(a, {"a": {"parent": {"nmse": 0.05}, "sites": {}}}),
            {"proposals": proposed, "checks": "trials"},
        )
        results[b] = (record(b, {}), {"audit": a})
        results[c] = (
            record(c, {"a": {"status": "no adequate mandatory comparison"}}),
            {"proposals": proposed, "screen": "sc"},
        )
        results[d] = (record(d, {}), {"one": c})
    monkeypatch.setattr(trial.audit, "suggestions", lambda *_: ideas)
    monkeypatch.setattr(
        trial, "summary", lambda root, name, *args: deepcopy(results[name])
    )
    with pytest.raises(ValueError, match="nominated sites"):
        trial.coupled(tmp_path, controlled, {"a"})
    arms = trial.coupled(tmp_path, controlled, set())["rows"]["a"]["arms"]
    assert set(arms) == {"starter", "extra", "proposed"}
    assert all(r["constrained"] is None and r["pair"] is None for r in arms.values())
    results["proposed"][0]["tasks"]["a"]["parent"]["nmse"] = 0.1
    with pytest.raises(ValueError, match="Different proposed equation"):
        trial.coupled(tmp_path, controlled, set())
