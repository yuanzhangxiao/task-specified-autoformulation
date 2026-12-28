"""Connection to the unmodified numerical fit, revision and forecast pipeline."""

import json
from pathlib import Path

import pytest

from scripts.discovery_llm import collect, runner
from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.model_discovery import cli, construct, fit, forecast, inputs, pipeline
from tests.test_discovery_llm_collect import response
from tests.test_flow_verifier_engine import reading
from tests.test_model_discovery_inputs import fresh, sketches
from tests.test_model_discovery_pipeline import one

MODEL = "gpt-oss-120b"


def transfer(wait, folder):
    assert wait["status"] == "awaiting_responses"
    receipt = collect.collect(
        Path(wait["plan"]), wait["plan_sha256"], folder, send=response
    )
    return (Path(receipt["path"]), receipt[p.SEAL])


def test_cli_uses_same_model_agnostic_candidates(tmp_path, monkeypatch, capsys):
    packet, request, dest = fresh(tmp_path)
    old = inputs.load(packet, request)
    v1 = sketches(old.data.brief)
    expected = construct.nominate_all(
        inputs.Problem(
            old.data, old.context, inputs.sketches(old.data.brief, v1), old.identity
        )
    )
    original = construct.nominate_all
    slots = []

    def reduce(problem):
        regular = original(problem)
        slots.append(regular["slots"])
        return {"slots": {"single": regular["slots"]["r20"]}}

    monkeypatch.setattr(construct, "nominate_all", reduce)
    for model in (MODEL, "gemma-4-31b-it", "qwen4-35b-a3b"):
        root = dest / model
        cmd = ["fit", str(packet), str(request), str(root), "--model", model]
        cli.main(cmd)
        waiting = json.loads(capsys.readouterr().out)
        path, pin = transfer(waiting, tmp_path / "workers" / model)
        cli.main([*cmd, "--reply", str(path), pin])
        result = json.loads(capsys.readouterr().out)
        assert result["model"] == model and result["sketch_requests"] == 4
        assert result["policy"] == "static" and result["attempts"] == 4
        assert slots[-1] == expected["slots"]
        cli.main([*cmd, "--verify"])
        assert json.loads(capsys.readouterr().out) == result
        t, row = forecast.model(packet, root, result[p.SEAL])
        assert row["language"]["profile"]["model"] == model
        assert row["language"]["turns"][0]["replies"] == pin
        cli.main(
            [
                "review",
                str(packet),
                str(root),
                result[p.SEAL],
                result["interpretation"],
            ]
        )
        assert json.loads(capsys.readouterr().out)["language"] == row["language"]
        for d in row["language"]["turns"][0]["draws"]:
            assert d["returned_model"] == model and not d["reasoning_reported"]
        q = {
            "packet": packet.name,
            "batch": [{"slot": "r", "schedule": integrate.inputs(t.rows[0])}],
        }
        assert not forecast.issue_batch(t.brief, row, q)["r"]["forecast"]["issues"]
    assert len(slots) == 6


def test_explicit_modes_and_reading_conflicts(tmp_path, monkeypatch, capsys):
    packet, request, dest = fresh(tmp_path)
    cli.main(["llm-settings"])
    assert json.loads(capsys.readouterr().out)["settings"] == p.SETTINGS
    cli.main(["llm-plan", str(packet), str(tmp_path / "export.json"), "--model", MODEL])
    pin = json.loads(capsys.readouterr().out)[p.SEAL]
    standalone = tmp_path / "remote"
    standalone.mkdir()
    for name in ("task.json", "proposer_prompt.txt"):
        (standalone / name).write_bytes((packet / name).read_bytes())
    assert runner.plan(standalone, tmp_path / "public.json", MODEL)[p.SEAL] == pin
    cmd = ["fit", str(packet), str(request), str(dest)]
    for flags in (
        ["--live"],
        ["--llm-feedback"],
        ["--repetition", "1"],
        ["--model", MODEL, "--order", "feedback"],
    ):
        with pytest.raises(ValueError, match="require"):
            cli.main([*cmd, *flags])
    with pytest.raises(ValueError):
        runner.run(packet, request, dest, model=MODEL, verify=True, live=True)
    one(monkeypatch)
    data = p.read(request)
    data.update(reading=reading("opposing_recovery"))
    request.write_text(json.dumps(data))
    paused = runner.run(packet, request, dest, model=MODEL, iterative=True)
    assert paused["plan_sha256"] == pin
    reply = transfer(paused, tmp_path / "worker")
    out = runner.run(
        packet, request, dest, model=MODEL, iterative=True, replies=(reply,)
    )
    assert out["revision"] == "needs_more_evidence" and out["sketch_requests"] == 4
    assert out["extra_starts"] == 0
    with pytest.raises(ValueError, match="differs"):
        runner.run(packet, request, dest, model=MODEL, iterative=False)
    with pytest.raises(ValueError, match="differs"):
        runner.run(packet, request, dest, model=MODEL, iterative=True, repetition=1)
    data.update(sketches=sketches(inputs.load(packet, request).data.brief))
    request.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="empty sketches"):
        runner.run(packet, request, tmp_path / "unexpected", model=MODEL)


@pytest.mark.parametrize(
    "requirement,expected_turns", [("route_via", 2), ("accumulated_opposition", 3)]
)
def test_staged_feedback_replay_uses_training_evidence(
    tmp_path, monkeypatch, requirement, expected_turns
):
    one(monkeypatch)
    packet, request, root = fresh(tmp_path)
    data = p.read(request)
    data.update(reading=reading(requirement))
    request.write_text(json.dumps(data))
    kwargs = {"model": MODEL, "iterative": True}
    result = runner.run(packet, request, root, **kwargs)
    turns = []
    while result["status"] == "awaiting_responses":
        turn = result["turn"]
        assert turn == len(turns) < 3
        plan = p.load(Path(result["plan"]), result["plan_sha256"])
        payload = json.loads(plan["jobs"][0]["body"]["messages"][1]["content"])
        if turn:
            assert plan["previous"] and "train_0" not in json.dumps(plan)
            summary = payload["training"]
            assert summary["training_nmse"] >= 0 and summary["equations"]
            assert any(c["action"] == "protect" for c in summary["binding_checks"])
            assert any(
                c["action"]
                in {
                    "edit_conflict",
                    "edit_response",
                    "test_alternative",
                    "test_attribution",
                }
                for c in summary["binding_checks"]
            )
            assert len(summary["previous_batch"]) == 10 * (turn - 1)
            errors = summary["mean_predicted_minus_observed"]["y1"]
            assert errors["worst_event_nmse"] >= errors["nmse"]
            assert errors["rms"]["final_sd"] + 1e-15 >= abs(errors["final_sd"])
            if turn == 1:
                assert summary["previous_offer"] is None
            else:
                assert summary["previous_offer"]["status"] == "invited"
                assert summary["previous_offer"]["structure"]["flows"]
                assert "relay <b>force</b>" not in str(summary)
                assert [
                    r["start"]
                    for r in summary["previous_batch"]
                    if r["source"] == "hosted_revision"
                ] == [0, 1]
        else:
            assert "training" not in payload
        turns.append(plan)
        reply = transfer(result, tmp_path / f"worker-{turn}")
        result = runner.run(packet, request, root, replies=(reply,), **kwargs)
    assert len(turns) == expected_turns
    first = p.load(root / "revision/round-0-plan.json")
    second = p.load(root / "revision/round-1-plan.json")
    assert first["offer"]["status"] == "invited"
    assert sum(v["source"] == "hosted_revision" for v in first["slots"].values()) == 2
    assert second["offer"]["status"] == (
        "duplicate" if expected_turns == 3 else "no_actionable_graph"
    )
    assert not any(v["source"] == "hosted_revision" for v in second["slots"].values())
    if expected_turns == 3:
        assert turns[2]["previous"] == p.read(root / "revision/round-0.json")[p.SEAL]
    assert result["sketch_requests"] == 3 + len(turns)
    assert result["revision"] == "construct" and result["extra_starts"] == 20
    result_file = p.read(root / "result.json")
    invitations = result_file["language"]["revision_invitations"]
    assert invitations[0]["slots"] == ["new-04-0", "new-04-1"]
    assert invitations[1]["requested"] == (expected_turns == 3)
    assert invitations[1]["status"] == second["offer"]["status"]
    assert result_file["strategies"]["revision"]["changes"]["protected"]
    monkeypatch.setattr(
        fit.solver, "evaluate", lambda *_: pytest.fail("unexpected fit")
    )
    assert result == runner.run(packet, request, root, verify=True, **kwargs)
    assert result == runner.run(packet, request, root, **kwargs)
    (root / "language/1/responses.json").unlink()
    with pytest.raises(ValueError):
        runner.run(packet, request, root, verify=True, **kwargs)
    monkeypatch.setattr(collect, "post", lambda *_: pytest.fail("duplicate call"))
    with pytest.raises(ValueError):
        runner.run(packet, request, root, live=True, **kwargs)


def test_unavailable_candidates_reported(tmp_path, monkeypatch):
    args = fresh(tmp_path)
    monkeypatch.setattr(construct, "nominate_all", lambda _: {"slots": {}})
    monkeypatch.setattr(collect, "post", response)
    result = runner.run(*args, model=MODEL, live=True, iterative=True)
    assert result["sketch_requests"] == 4 and result["status"] == "no_eligible_fit"
    assert pipeline.summary(p.read(args[2] / "result.json"))["eligible"] == 0
