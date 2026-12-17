"""Evidence can constrain joint graph search while its open readings stay open."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import rehearsal_fit, transfer_panel
from autoformalism.research import revision_rehearsal as study
from scripts import run_revision_rehearsal as runner
from scripts import score_revision_rehearsal as score
from tests.test_candidate_fitting import _case


def test_deductions_reduce_transitively_and_never_weaken_original_path():
    c, train = transfer_panel.train_case("linear")
    base = deepcopy(c)
    base["required_paths"] = c["required_paths"][1:]
    base["requirements"] = c["requirements"][1:]
    old = deepcopy(base)
    plan = study.diagnose(base, train)
    assert base == old
    assert plan["required"] == [["drive", "receiver"], ["drive", "source"]]
    assert plan["revised"]["required_paths"][0] == c["required_paths"][1]
    new = plan["revised"]["required_paths"][1:]
    assert len(new) == 1 and new[0]["target"] == "source"
    assert all(d["action"] == "propose_relaxation" for d in plan["challenges"])
    chain = {"source": ["drive"], "lag": ["source"], "receiver": ["lag"]}
    assert not study.conflicts(plan, chain)
    assert study.conflicts(plan, chain | {"receiver": []}) == [
        "missing response drive -> receiver"
    ]
    assert len(study.conflicts(plan, chain | {"source": []})) == 2
    assert study.diagnose(base, train[::-1])["revised"] == plan["revised"]


def test_public_hard_prohibition_or_incoherent_preparation_cannot_be_overridden():
    c, train = transfer_panel.train_case("linear")
    for extra in [{"initialization_mode": "free"}, {"forbidden_inputs": ["drive"]}]:
        result = study.construct(c | extra, train)
        assert result["plan"]["blockers"] and not result["arms"]
        assert score.select(result, {}, {})["status"] == "abstain"
    for split in ("val_X", "test_X"):
        with pytest.raises(ValueError, match="train"):
            study.construct(c, [train[0] | {"trajectory_id": split}, *train[1:]])
    with pytest.raises(ValueError, match="Mismatched"):
        study.diagnose(c | {"external_inputs": []}, train)


def test_coincident_signal_nominates_only_a_hypothesis_and_uses_no_names():
    c, train = transfer_panel.train_case("linear")
    c["required_paths"] = c["required_paths"][1:]
    c["requirements"] = c["requirements"][1:]
    c.update(auxiliaries=["alt"])
    for r in train:
        r["auxiliaries"] = {"alt": r["inputs"]["drive"]}
    d = study.diagnose(c, train)
    assert not d["required"] and d["revised"] == c
    assert d["open_inputs"] == ["drive"] and d["suggestions"]
    assert all(t["confidence"] == "unresolved" for t in d["challenges"])
    assert d["suggestions"][0]["witness"]["other_changes"] == ["alt"]

    # Replace all identifiers in the contract and data. No task name or
    # reviewed specification is required at this boundary.
    def renamed(obj):
        if isinstance(obj, dict):
            if "requirement_id" in obj:
                return {k: renamed(v) for k, v in obj.items()}
            return {renamed(k): renamed(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [renamed(v) for v in obj]
        if isinstance(obj, str):
            return {"drive": "f", "source": "m", "receiver": "q", "alt": "n"}.get(
                obj, obj
            )
        return obj

    other = study.diagnose(renamed(c), renamed(train))
    assert other["suggestions"] == renamed(d["suggestions"])
    assert other["open_inputs"] == ["f"]


def _selection_fixture():
    c, spec, train = _case()
    spec["family"] = "linear"
    result = rehearsal_fit.fit(c, spec, train, calls_per_start=20)
    d = study.diagnose(c, train)
    return (
        {"plan": d, "arms": {"revised": [{"spec": spec}]}, "reservation": {}},
        {"revised": ["k"]},
        {"k": result},
    )


def test_guarded_export_preserves_unresolved_readings_and_original_inputs():
    panel, roster, fits = _selection_fixture()
    result = score.select(panel, roster, fits)
    assert result["status"] == "conditional_hypotheses"
    assert result["models"]["k"]["qualified"]
    assert result["models"]["k"]["before_recovery"] == "continue_fit"
    assert result["arms"]["revised"]["retained"] == ["k"]
    assert result["open_inputs"] == ["d", "v"]
    questions = result["hypothetical_readings"]
    assert questions["d"]["ambiguous"]["confidence"] == "unresolved"
    assert len(questions["d"]["ambiguous"]["compatible"]) == 2
    assert questions["d"]["incorrect"]["compatible"][0]["models"] == []
    assert questions["u"]["incorrect"]["judgement"] == "contradicted"
    assert questions["u"]["incorrect"]["compatible"][0]["models"] == ["k"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_missed_contrast_prevents_recommendation_even_with_small_aggregate_error():
    panel, roster, fits = _selection_fixture()
    candidate = fits["k"]
    assert candidate["metrics"]["nmse"] < 1e-12
    candidate["curves"][2]["predicted"]["y"][2] += 1.0
    result = score.select(panel, roster, fits)
    assert result["status"] == "abstain"
    assert "missed recorded contrast" in result["models"]["k"]["reasons"]
    candidate["audit"]["reasons"] = ["failure"]
    with pytest.raises(ValueError, match="Incomplete"):
        score.select(panel, roster, fits)


def test_unresolved_interpretation_and_no_feasible_model_are_different(monkeypatch):
    monkeypatch.setattr(runner.prose_reader, "incumbent", lambda *_: None)
    case = runner.read_public("t2-easy")
    result = runner._panel(case)
    assert result["plan"]["blockers"] == ["unresolved public roles"]
    assert score.select(result, {}, {})["reasons"] == ["unresolved public roles"]


def test_training_only_rosters_and_identity_verified(monkeypatch, tmp_path):
    # A genuine construction run on independently simulated observations.
    c, train = transfer_panel.train_case("linear")
    row = {"contract": c, "train": train, "reader": "fixture"}
    monkeypatch.setattr(runner, "inputs", lambda: {"exercise": row})
    report = runner.run(tmp_path)
    assert len(report["fits"]) == 3
    locked = score.run(tmp_path)
    panel = locked["cases"]["exercise"]
    assert panel["reservation"]["status"] == "reserved"
    assert all(len(a["tested"]) == 2 for a in panel["arms"].values())

    def forbidden(*_args, **_kwargs):
        pytest.fail("A resumed run should not fit or construct again")

    monkeypatch.setattr(runner.rehearsal_fit, "fit", forbidden)
    monkeypatch.setattr(study, "construct", forbidden)
    assert runner.run(tmp_path) == report
    assert score.run(tmp_path) == locked
    rep = next((tmp_path / "fits").glob("*.json"))
    j = json.loads(rep.read_text())
    j["result"]["status"] = "forged"
    rep.write_text(json.dumps(j))
    with pytest.raises(ValueError):
        score.run(tmp_path)
    train[0]["targets"]["source"][1] += 1
    with pytest.raises(ValueError, match="differs"):
        runner.run(tmp_path)


def test_a_newly_required_optional_signal_gets_its_own_clamp():
    c, spec, train = _case()
    spec["family"] = "linear"
    c["required_inputs"] = []
    plan = study.diagnose(c, train)
    record = rehearsal_fit.fit(c, spec, train, calls_per_start=90)
    assert "u" not in record["audit"]["input_use"]
    assert score.qualify(plan, record, train)["channels"]["u"]["y"]["resolved"]
    assert "u" not in record["audit"]["input_use"]
    with pytest.raises(ValueError, match="mismatched"):
        score.qualify(plan, record, train[:-1])


def test_real_joint_fit_with_unresolved_causal_evidence(tmp_path):
    # An extra measured signal changes between the two preparations' runs.
    # It is absent from the simulator. The solver only sees the observations.
    c, rows = transfer_panel.train_case("linear")
    c["auxiliaries"] = ["drift"]
    c["units"]["drift"] = "dimensionless"
    for j, r in enumerate(rows):
        r["auxiliaries"]["drift"] = [(j + 1) * t / r["time"][-1] for t in r["time"]]
    panel = study.construct(c, rows)
    assert panel["plan"]["open_inputs"] == ["drive"]
    assert not panel["plan"]["required"]
    assert panel["reservation"]["status"] == "reserved"
    fits = {}
    keys = []
    for entry in panel["arms"]["revised"]:
        spec = entry["spec"]
        key = runner.content_hash([c, spec, rows])
        keys.append(key)
        runner._job((tmp_path, key, {"contract": c, "train": rows}, spec, key))
        fits[key] = runner.sealed_read(tmp_path / "fits" / f"{key}.json")["result"]
    result = score.select(panel, {"revised": keys}, fits, rows)
    assert result["status"] == "conditional_hypotheses"
    assert result["recommendations"]
    assert all(r["unconfirmed_inputs"] == ["drive"] for r in result["recommendations"])
    assert result["obligations"]["drive"]["judgement"] == "unresolved"
    assert result["hypothetical_readings"]["drive"]["incorrect"]["compatible"] == [
        {"reading": ["independent"], "models": []}
    ]


def test_report_counts_evidence_once_and_escapes_labels():
    from scripts import report_revision_rehearsal as report

    w = {"driver": "u", "target": "y", "events": ["a", "b"], "time": 1}
    checks = [w | {"excluded": x} for x in ("independent", "current_only")]
    assert len(report.unique_checks({"contrasts": checks})) == 1
    assert "&lt;x&gt;" in report.table(["Input"], [["<x>"]])
    safe = report.describe({"arms": {}, "reasons": ["<test>"]}, {}, {})
    assert "&lt;test&gt;" in safe
    assert "<test>" not in safe


def test_report_rejects_unlinked_review(tmp_path):
    from scripts import report_revision_rehearsal as report

    runner.sealed_write(tmp_path / "selection.json", {"cases": {}})
    runner.sealed_write(tmp_path / "review.json", {"selection": "stale"})
    with pytest.raises(ValueError, match="Mismatched report"):
        report.render(tmp_path)


def test_replay_sensitivity_never_counts_a_wrong_direction():
    from scripts import report_revision_rehearsal as report

    item = {"same_direction": True, "error_bound": 0.5, "tolerance": 0.05}
    checks = [item, item | {"same_direction": False}]
    assert report.coverage([], 10) == "—"
    assert report.coverage(checks, 1) == "0/2"
    assert report.coverage(checks, 10) == "1/2"
    assert report.coverage(checks, 50) == "1/2"


def test_conditional_export_follows_the_locked_integrated_decision(
    tmp_path, monkeypatch
):
    from scripts import explain_integrated_decision as link
    from tests.test_integrated_training import _panel_run

    c, s, t = _case()
    run = _panel_run(tmp_path, monkeypatch, c, s, t)
    root = tmp_path / "selected"
    d = run(root, calls=90)
    assert d["status"] == "selected"
    first = link.explain(root)
    assert first == link.explain(root)
    assert first["status"] == "conditional_hypothesis"
    assert first["inputs"]["u"]["confidence"] == "conditional_deduction"
    assert first["unconfirmed_inputs"] == ["d", "v"]
    assert first["hypothesis"]["routes"]["u"]["y"] == ["u", "y"]
    path = root / "model.json"
    model = runner.sealed_read(path)
    assert first["hypothesis"]["formula"]["parameters"] == model["fit"]["parameters"]
    path.write_text(json.dumps(model | {"id": "unselected"}))
    with pytest.raises(ValueError, match="digest"):
        link.explain(root)


def test_no_model_on_integrated_conflict(tmp_path, monkeypatch):
    from scripts import explain_integrated_decision as link
    from tests.test_integrated_specification import _panel
    from tests.test_integrated_training import _panel_run

    c, rows = _panel()
    c["forbidden_inputs"] = ["pulse"]
    run = _panel_run(tmp_path, monkeypatch, c, None, rows)
    root = tmp_path / "conflict"
    run(root)
    decision = link.explain(root)
    assert decision["status"] == "abstain"
    assert decision["conflict"]["forbidden_responses"]
    assert decision["hypothesis"] is None


def test_plot_shows_prediction_at_observation_time_on_irregular_grid():
    from scripts import report_revision_rehearsal as report

    witness = {
        "target": "y",
        "events": ["a", "b"],
        "time": 4.0,
        "difference": 3,
        "other_changes": ["w"],
    }
    curves = {
        "a": {"time": [0, 4], "observed": {"y": [0, 1]}, "predicted": {"y": [0, 2]}},
        "b": {"time": [0, 4], "observed": {"y": [0, 4]}, "predicted": {"y": [0, 4.5]}},
    }
    plot = report._figure("x", witness, {"M1": curves})
    assert "<td>3</td><td>2.5</td>" in plot
    assert "Also changed w" in plot
