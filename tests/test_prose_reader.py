"""Exercise language boundaries with invented tasks and a simulated provider."""

from copy import deepcopy

import pytest

from autoformalism.research import prose_reader as lang
from scripts import run_prose_reader as trial

TEXT = """Generate amount and index. Driver signal must feed amount after a delay.
Use signal and pulse as the forcings.
The initial amount is observed. Other starts use only available information.
The index controls a delayed removal from amount. Base is supplied as floor."""
ROWS = [
    {
        "trajectory_id": "train_000",
        "time": [0, 1],
        "targets": {"amount": [34.321, 0], "index": [0, 0]},
        "inputs": {"signal": [0, 0], "pulse": [0, 0]},
        "auxiliaries": {"floor": [0, 0]},
        "covariates": {},
    }
]
SILENT = {"value": "unspecified", "evidence": "none"}
ANSWER = {
    "inputs": {k: {"value": "required", "evidence": "L2"} for k in ("signal", "pulse")},
    "nonnegative": dict.fromkeys(["amount", "index"], SILENT),
    "initial_reading": {"value": "explicit", "evidence": "L3"},
    "causal_initialization": {"value": "explicit", "evidence": "L3"},
    "hidden_preparation": SILENT,
    "m1": {"kind": "delayed_path", "evidence": "L1"},
    "m2": {"kind": "delayed_removal", "evidence": "L4"},
    "m3": {"kind": "unused", "evidence": "none"},
}
PARTS = {
    "m1": {"status": "complete", "driver": "signal", "endpoint": "amount"},
    "m2": {
        "status": "complete",
        "driver": "index",
        "endpoint": "latent",
        "stock": "amount",
        "baseline": "floor",
    },
}


def test_no_headings_no_release_and_no_measurements():
    for item in [lang.reading(TEXT, ROWS), *lang.bindings(TEXT, ROWS, ANSWER).values()]:
        assert "34.321" not in str(item) and "train_000" not in str(item)
    with pytest.raises(ValueError, match="training"):
        lang.reading(TEXT, [ROWS[0] | {"trajectory_id": "val_0"}])
    with pytest.raises(ValueError, match="missing"):
        lang.reading(TEXT.replace("signal", "other"), ROWS)
    row = lang.interpret(TEXT, ROWS, ANSWER, PARTS)
    assert row["route"] == "provisional" and "contract" not in row
    assert row["assumed_nonnegative"] == ["index"]
    assert row["reply"]["initialization"] == "causal"
    assert row["evidence"]["initial_reading"]["value"] == "explicit"
    assert row["evidence"]["measured_at_start"] == ["amount", "index"]
    assert "pulse" in row["candidate"]["required_inputs"]
    assert all(x["source"] != "pulse" for x in row["candidate"]["required_paths"])
    assert row["candidate"]["removal"]["stock"] == "amount"
    assert row["candidate"]["assumptions"]


@pytest.mark.parametrize(
    "mode",
    [
        "bad_line",
        "missing",
        "extra",
        "bad_driver",
        "bad_enum",
        "uncited",
        "repeat",
        "abstain",
        "conflict",
        "prohibition",
        "common",
        "bad_initial",
    ],
)
def test_abstains_on_invalid_or_conflicting_evidence(mode):
    ans, parts = deepcopy(ANSWER), deepcopy(PARTS)
    text = TEXT
    if mode == "bad_line":
        ans["m1"]["evidence"] = "L91"
    if mode == "missing":
        parts.pop("m1")
    if mode == "extra":
        parts["m1"]["recipe"] = "run code"
    if mode == "bad_driver":
        parts["m2"]["driver"] = "amount"
    if mode == "bad_enum":
        parts["m1"]["driver"] = "ghost"
    if mode == "uncited":
        ans["causal_initialization"]["evidence"] = "none"
    if mode == "repeat":
        ans["m3"] = ans["m1"]
        parts["m3"] = parts["m1"]
    if mode == "abstain":
        ans["m3"] = {"kind": "unresolved", "evidence": "L4"}
    if mode == "conflict":
        parts["m1"]["status"] = "contradiction"
    if mode == "prohibition":
        text += " Do not use the second input."
    if mode == "common":
        text += " Unobserved initial quantities are shared across runs."
    if mode == "bad_initial":
        ans["hidden_preparation"] = {"value": "individual", "evidence": "L3"}
    result = lang.interpret(text, ROWS, ans, parts)
    assert result["route"] == "abstain"
    assert "candidate" not in result


def test_no_reply_cannot_displace_a_verified_route(monkeypatch):
    monkeypatch.setattr(lang.common_prompt, "interpret", lambda t, r: {"plan": 123})
    out = lang.interpret(TEXT, ROWS, None, {})
    assert out["route"] == "common" and out["contract"] == {"plan": 123}
    assert out["status"] == "unresolved"


def test_cached_reads_and_per_role_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "pairs", lambda _: {"case": ("a", TEXT, ROWS)})
    first = trial.batch(tmp_path, tmp_path, "reading")
    with pytest.raises(ValueError, match="Incomplete"):
        trial.batch(tmp_path, tmp_path, "bindings")
    monkeypatch.setattr(
        trial.transport, "audit", lambda _: {"p00": {"status": "valid"}}
    )
    monkeypatch.setattr(trial.transport, "responses", lambda _: {"p00": ANSWER})
    other = trial.batch(tmp_path, tmp_path, "bindings")
    assert other == trial.batch(tmp_path, tmp_path, "bindings")
    assert list(other["tasks"]["case"]["calls"]) == ["m1", "m2"]
    assert other["context"] and first["context"] is None
    monkeypatch.setattr(
        trial, "pairs", lambda _: {"case": ("a", TEXT + " Something else.", ROWS)}
    )
    with pytest.raises(ValueError, match="Different batch"):
        trial.batch(tmp_path, tmp_path, "bindings")


def test_measured_level_and_causal_restriction_coexist():
    text = "Predict depth from local. No transfer from remote. Use size and sill."
    rows = [
        ROWS[0]
        | {
            "targets": {"depth": [0, 0]},
            "auxiliaries": {},
            "covariates": {"size": 10, "sill": 1},
            "inputs": {"local": [0, 0], "remote": [0, 0]},
        }
    ]

    def claim(v):
        return {"value": v, "evidence": "L1"}

    ans = ANSWER | {
        "m1": {"kind": "isolated_storage", "evidence": "L1"},
        "m2": ANSWER["m3"],
        "nonnegative": {"depth": SILENT},
        "inputs": {"local": claim("required"), "remote": claim("forbidden")},
        "causal_initialization": claim("explicit"),
        "initial_reading": claim("explicit"),
    }
    parts = {
        "m1": {
            "status": "complete",
            "driver": "local",
            "endpoint": "depth",
            "area": "size",
            "threshold": "sill",
        }
    }
    text += " The initial depth is observed and initialization is causal."
    assert lang.interpret(text, rows, ans, parts)["candidate"]["required_inputs"] == [
        "local"
    ]
    parts["m1"]["threshold"] = "size"
    assert lang.interpret(text, rows, ans, parts)["status"] == "unresolved"


def test_end_to_end_preview_of_invented_loss_equations():
    from scripts.score_prose_reader import _preview

    time = list(range(24))
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": time,
            "targets": {
                "amount": [2 + i + t / 27 for t in time],
                "index": [1 + i + 0.2 * t for t in time],
            },
            "inputs": {
                "signal": [i + 0.2 * t for t in time],
                "pulse": [float(t > 7) for t in time],
            },
            "auxiliaries": {"floor": [0.1 + t / 200 for t in time]},
            "covariates": {},
        }
        for i in (1, 2, 3)
    ]
    out = lang.interpret(TEXT, rows, ANSWER, PARTS)
    shortlist = _preview(out["candidate"], rows)
    assert len(shortlist["shortlist"]) > 0, shortlist


def test_prose_follow_only_sends_pending_bindings(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="reading first"):
        trial.follow(tmp_path, tmp_path, float("inf"))
    monkeypatch.setattr(trial, "pairs", lambda _: {"case": ("a", TEXT, ROWS)})
    trial.batch(tmp_path, tmp_path, "reading")
    sent, fetched = [], set()

    def statuses(p):
        return {"p00": {"status": "valid" if p.name in fetched else "pending"}}

    def remote(p, action):
        if action == "fetch":
            fetched.add(p.name)
        else:
            sent.append(p.name)

    monkeypatch.setattr(trial.transport, "audit", statuses)
    monkeypatch.setattr(trial.transport, "responses", lambda _: {"p00": ANSWER})
    monkeypatch.setattr(trial.transport, "remote", remote)
    monkeypatch.setattr(trial.controller, "wait_until_complete", lambda *_: None)
    trial.follow(tmp_path, tmp_path, float("inf"))
    trial.follow(tmp_path, tmp_path, float("inf"))
    assert sent == ["bindings"] and fetched == {"reading", "bindings"}


def test_full_mock_run_is_blind_until_freeze(tmp_path, monkeypatch):
    import json

    from scripts import review_interpreted_routes as review
    from scripts import score_prose_reader as score

    packet = tmp_path / "release"
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(TEXT)
    monkeypatch.setattr(trial.previous.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(
        trial, "pairs", lambda _: {"case/original": ("release", TEXT, ROWS)}
    )
    expected = lang.assemble(TEXT, ROWS, ANSWER, PARTS)["reply"]

    def audit(path, answer):
        assert path == packet and answer == expected
        assert (tmp_path / "interpretations.json").is_file()
        return {"expected": expected}

    monkeypatch.setattr(review, "audit_reply", audit)
    monkeypatch.setattr(score, "_preview", lambda *_: {"shortlist": ["model"]})

    replies = {"reading": ANSWER, **PARTS}
    for step in ("reading", "bindings"):
        index = trial.batch(tmp_path, tmp_path, step)
        calls = index["tasks"]["case/original"]["calls"]
        manifest = trial.transport.worker.load_manifest(tmp_path / step)

        def send(_, body, calls=calls, manifest=manifest):
            (key,) = [
                k for k, lab in calls.items() if manifest["requests"][lab] == body
            ]
            return {
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": json.dumps(replies[key])},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 18},
            }

        trial.transport.worker.transport.run(
            tmp_path / step,
            "http://127.0.0.1:1234",
            send,
            read_manifest=trial.transport.worker.load_manifest,
        )
    result = score.score(tmp_path, tmp_path)
    assert result == score.score(tmp_path, tmp_path)
    row = result["tasks"]["case/original"]
    assert row["exact"] and row["candidate"]
    assert not row["expanded_exact"]  # initial reading differs from the cohort labels
    assert score.metrics([row])["new_correct"] == 0


def test_finish_requires_prior_submission_and_scores_after_collection(
    tmp_path, monkeypatch
):
    from scripts import report_prose_reader as report
    from scripts import score_prose_reader as score

    with pytest.raises(ValueError, match="reading first"):
        trial.finish(tmp_path, tmp_path, 0)
    (tmp_path / "reading").mkdir()
    (tmp_path / "reading/index.json").write_text("{}")
    calls = []
    monkeypatch.setattr(trial, "follow", lambda *_: calls.append("follow"))
    monkeypatch.setattr(score, "score", lambda *_: calls.append("score"))
    monkeypatch.setattr(report, "render", lambda *_: calls.append("render"))
    with trial._lock(tmp_path), pytest.raises(TimeoutError):
        trial.finish(tmp_path, tmp_path, 0)
    assert not calls
    trial.finish(tmp_path, tmp_path, float("inf"))
    assert calls == ["follow", "score", "render"]
