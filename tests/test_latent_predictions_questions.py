"""The contrast language is independent of scientific names and numerical labels."""

import json
from pathlib import Path

import pytest

from scripts.latent_hybrid import worker
from scripts.latent_predictions import pair_worker, questions, sources


def example():
    return {
        "text": "A sensor receives a delayed optical signal.",
        "role": {
            "driver": "intensity",
            "recipient": "pixel",
            "quantity": "rate",
            "sign": -1,
        },
        "external": ["shutter"],
    }


def reply():
    return {
        "wave": "pulse",
        "amplitude": "one",
        "read_at": "half",
        "isolated": "A_higher",
        "isolated_prediction": "Signed response.",
        "input": "shutter",
        "event": "briefest",
        "window": "later",
        "statistic": "mean",
        "field": "undetermined",
        "field_prediction": "A delayed effect.",
    }


def test_pair_order_and_public_only(tmp_path):
    plan = questions.plans(
        {"q1": {}, "q2": {}}, {"q1": example(), "q2": example()}, "qwen"
    )["serial-0"]
    gen = list(pair_worker.batch(worker, plan))
    assert len(gen) == 4
    assert not any(k in json.dumps(plan) for k in ('"q1"', '"q2"', '"nmse"'))
    a, b = [json.loads(r["messages"][1]["content"]) for _, r in gen[:2]]
    assert a["A"] == b["B"] and a["B"] == b["A"]
    assert a["recipient_quantity"] == "rate" and a["coefficient_of_h"] == "negative"
    assert gen[0][1]["seed"] == gen[1][1]["seed"] == 100
    assert (
        questions.translate("B_higher", 1)
        == questions.translate("A_higher", 0)
        == "single"
    )
    assert questions.translate("same", 1) == "same"
    assert questions.translate("undetermined", 0) == "undetermined"
    questions.stage(tmp_path, plan)
    questions.stage(tmp_path, plan)
    with pytest.raises(ValueError):
        questions.stage(tmp_path, plan | {"revision": "new"})


def test_cached_replies_and_reordered_ledger(tmp_path, monkeypatch):
    plan = questions.plans({"q": {}}, {"q": example()}, "qwen")["rescaled-0"]
    questions.stage(tmp_path, plan)
    monkeypatch.setattr(worker, "requests", lambda cfg: pair_worker.batch(worker, cfg))
    calls = []

    def provider(url, body):
        calls.append(url)
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(reply())}}
            ],
            "usage": {"total_tokens": 28},
        }

    for _ in range(2):
        worker.run(tmp_path, "http://127.0.0.1:8731", provider)
    assert len(calls) == 4
    out = questions.replies(tmp_path, plan)
    assert [r["status"] for r in next(iter(out.values()))] == ["valid"] * 4
    f = Path(tmp_path / "calls.jsonl")
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[2:]) + "\n")
    with pytest.raises(ValueError, match="Missing responses"):
        questions.replies(tmp_path, plan)


def test_reject_undefined_tokens_unsafe_prose_and_off_schema():
    schema = questions.packet(**example(), rival="saturating")["schema"]

    def read(text):
        return questions.parse(
            {"status": "responded", "finish": "stop", "content": text}, schema
        )

    assert read(json.dumps(reply())) == ("valid", reply())
    assert (
        read(json.dumps(reply() | {"field_prediction": "A\u00a0B"}))[1][
            "field_prediction"
        ]
        == "A B"
    )
    assert not read('{"field":"same",' + json.dumps(reply())[1:])[1]
    for item in [
        {"input": "camera"},
        {"window": "peak+5"},
        {"code": "bad"},
        {"field_prediction": "\x00"},
        {"field_prediction": "x" * 641},
    ]:
        assert not read(json.dumps(reply() | item))[1]
    assert questions.parse({"status": "responded", "finish": "length"}, schema) == (
        "truncated",
        {},
    )


def test_rank_depends_on_graph_only_and_keeps_equal_priority():
    base = {
        "hidden": "h",
        "time_constant": 2,
        "driver": "a",
        "target": "a",
        "direct_slope": 1,
    }
    ab = base | {"target": "b", "direct_slope": -1}
    alias = base | {"hidden": "h2", "direct_slope": None}
    third = ab | {"hidden": "h3"}
    for u, v in (("s", "q"), ("signal", "flux")):
        names = {"a": u, "b": v}
        test = sources.readers([base, ab, alias, third], names, [[u, v, -1]])
        assert test == [ab, third]
        assert sources.readers([base, ab], names, []) == [base, ab]
        assert sources.readers([alias], names, []) == []


def test_direct_control_is_matched_and_uses_separate_receipts(tmp_path, monkeypatch):
    from scripts.latent_predictions import direct, direct_worker

    group = questions.plans({"q": {}}, {"q": example()}, "qwen")["serial-0"]
    plan = group | {"mode": "direct", "groups": [list(group["packets"])]}
    direct.build(tmp_path, plan)
    monkeypatch.setattr(
        worker, "requests", lambda cfg: direct_worker.batch(worker, pair_worker, cfg)
    )
    original = dict(pair_worker.batch(worker, group))
    assert len(list(worker.requests(plan))) == len(original) == 4
    for key, body in worker.requests(plan):
        assert body.pop("chat_template_kwargs") == {"enable_thinking": False}
        assert body | {"reasoning_effort": "low"} == original[key]
    with pytest.raises(ValueError):
        list(worker.requests(plan | {"groups": plan["groups"] * 2}))

    def send(url, body):
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(reply())}}
            ],
            "usage": {"total_tokens": 28},
        }

    worker.run(tmp_path, "http://127.0.0.1:8731", send)
    worker.run(tmp_path, "http://127.0.0.1:8731", lambda *_: pytest.fail())
    out = direct.replies(tmp_path, plan)
    assert [d["status"] for d in next(iter(out.values()))] == ["valid"] * 4
    with pytest.raises(ValueError):
        questions.replies(tmp_path, plan)


def test_time_limit_retains_even_empty_length_stops_and_protects_adapter(tmp_path):
    from scripts.formal_evaluation import identity as ids
    from scripts.latent_predictions import direct, direct_worker, resume

    source = tmp_path / "before"
    dest = tmp_path / "after"
    group = questions.plans({"q": {}}, {"q": example()}, "qwen")["serial-0"]
    plan = group | {
        "mode": "direct",
        "groups": [list(group["packets"])],
        "direct": ids.sha(Path(direct_worker.__file__)),
    }
    direct.build(source, plan)
    first, next_call, *_ = direct_worker.batch(worker, pair_worker, plan)
    source_log = source / "calls.jsonl"
    with source_log.open("w") as stream:
        key, body = first
        identity = worker.identity(plan, body)
        worker.append(stream, key, identity | {"status": "reserved"})
        worker.append(
            stream,
            key,
            identity | {"status": "responded", "finish": "length", "content": None},
        )
        key, body = next_call
        worker.append(stream, key, worker.identity(plan, body) | {"status": "reserved"})
    old = worker.requests
    saved = source_log.read_bytes()
    with pytest.raises(ValueError, match="interrupt"):
        resume.copy(plan, source, dest, "42", "RUNNING")
    assert not dest.exists() and worker.requests is old
    with pytest.raises(ValueError, match="Wrong prompt"):
        resume.copy(plan | {"mode": "other"}, source, dest, "42", "TIMEOUT")
    info = resume.copy(plan, source, dest, "42", "TIMEOUT")
    assert worker.requests is old and info["remaining"] == 3
    assert info["unanswered_reservation"] == [next_call[0]]
    assert saved == source_log.read_bytes()
    assert (dest / "calls.jsonl").read_bytes() == saved.rsplit(b"\n", 2)[0] + b"\n"
    assert (dest / "run.sh").read_bytes() == (source / "run.sh").read_bytes()
    with pytest.raises(ValueError, match="continuation"):
        resume.copy(plan, source, dest, "42", "TIMEOUT")
    (source / "direct_worker.py").write_text("# changed")
    with pytest.raises(ValueError, match="adapter"):
        resume.copy(plan, source, tmp_path / "else", "42", "TIMEOUT")
