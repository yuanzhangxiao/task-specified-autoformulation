"""No external calls. Check provenance, independent parsing and model settings."""

import json
from pathlib import Path

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm.dialogue import Dialogue, Waiting
from scripts.function_revision import exchange
from tests.test_feedback_paths_campaign import brief

GOOD = {"first": "sigmoid()", "second": "exp(T)**2", "third": "T*exp(-T**2)"}


def answer(body, shapes=GOOD):
    return (
        200,
        0,
        {
            "model": body["model"],
            "id": "functional-" + str(body["seed"]),
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(shapes)}}
            ],
        },
    )


def test_decode_does_not_admit_instructions_or_duplicate_slots():
    def parse(obj, reason="stop"):
        return exchange.decode({"content": obj, "finish": reason})

    assert parse(json.dumps(GOOD), "length")["status"] == "unfinished"
    for invalid in (
        None,
        "{}",
        '{"first":"T","first":"T"}',
        json.dumps(GOOD | {"code": "T"}),
    ):
        assert parse(invalid)["status"] == "invalid_object"
    partial = {"first": "sigmoid", "second": "__import__('os')", "third": "sigmoid(T)"}
    result = parse(json.dumps(partial))
    assert result["operations"] == ["sigmoid(T)"]
    assert result["slots"] == {
        "first": "parsed",
        "second": "invalid",
        "third": "duplicate",
    }
    partial.update(first="tanh", third="Y")
    assert parse(json.dumps(partial))["status"] == "no_new_form"


@pytest.mark.parametrize("model", p.MODELS)
def test_offline_turn_is_bound_to_previous_fit_and_cannot_be_reused(tmp_path, model):
    spec = p.profile(model, 2)
    plan = exchange.invitation(brief(), spec, p.digest("fitted"), {"sample": 1})
    folder = tmp_path / "language"
    dialog = Dialogue(folder, spec)
    with pytest.raises(Waiting) as pending:
        exchange.ask(dialog, plan)
    w = pending.value
    calls = []

    def send(body):
        calls.append(body)
        return answer(body)

    done = collect.collect(w.path, w.pin, tmp_path / "work", send=send)
    where = Path(done["path"])
    assert len(calls) == 1 and calls[0]["seed"] == 25001
    assert calls[0]["model"] == model and calls[0]["temperature"] == 0.7
    assert calls[0]["max_tokens"] == 1760
    assert json.loads(calls[0]["messages"][1]["content"]) == {"training": {"sample": 1}}
    dialog.receive(where, done[p.SEAL])
    log = exchange.ask(dialog, plan)
    assert log["draws"][0]["status"] == "parsed"
    for d in [Dialogue(folder, spec, verify=True), Dialogue(folder, spec, live=True)]:
        assert exchange.ask(d, plan) == log
    with pytest.raises(ValueError, match="Reused"):
        exchange.ask(Dialogue(folder, spec, ids={"functional-25001"}), plan)
    with pytest.raises(ValueError, match="digest"):
        exchange.ask(Dialogue(folder, spec), plan | {"previous": p.digest("other")})
    other = Dialogue(tmp_path / "other", spec)
    other.receive(where, done[p.SEAL])
    with pytest.raises(ValueError, match="Unexpected"):
        exchange.ask(other, plan | {"previous": p.digest("other")})
    (folder / "1" / "responses.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        exchange.ask(Dialogue(folder, spec, live=True), plan)
