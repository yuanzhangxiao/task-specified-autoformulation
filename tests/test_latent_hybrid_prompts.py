"""Paired public nominations are opaque data, never executable code."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from autoformalism.research.formal_task import Task
from scripts.latent_hybrid import propose, worker
from tests.test_formal_task import case


def packet():
    return propose.packet(
        "A fictional tank without measurements.", Task.model_validate(case())
    )


@pytest.mark.parametrize("model", list(worker.MODELS))
def test_paired_budget_cache_and_corruption(tmp_path, model):
    prompt = packet()
    plan = {
        "model": model,
        "revision": worker.MODELS[model][1],
        "worker": sha256(Path(worker.__file__).read_bytes()).hexdigest(),
        "packets": {"e" * 64: prompt},
    }
    propose.stage(tmp_path, plan)
    calls = list(worker.requests(plan))
    assert len(calls) == 10
    for (k, left), (_, right) in zip(calls[::2], calls[1::2], strict=True):
        assert k.endswith("-guided")
        assert {j: v for j, v in left.items() if j != "response_format"} == right
    count = []

    def fake(_url, body):
        count.append(body)
        return {
            "model": body["model"],
            "usage": {"total_tokens": 21},
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"states":[]}'}}
            ],
        }

    for _ in range(2):
        worker.run(tmp_path, "http://127.0.0.1:8020", fake)
        assert {r["status"] for r in propose.collect(tmp_path, plan)} == {"invalid"}
    assert len(count) == 10
    path = tmp_path / "calls.jsonl"
    path.write_text(path.read_text().replace("responded", "invalid", 1))
    with pytest.raises(ValueError, match="Damaged"):
        propose.collect(tmp_path, plan)
    with pytest.raises(ValueError, match="local"):
        worker.run(tmp_path, "https://example.org", fake)


def test_reject_unavailable_names_duplicate_fields_and_truncation():
    schema = packet()["schema"]
    state = {
        "driver": "u",
        "target": "y",
        "effect": "raises",
        "name": "storage",
        "basis": "hypothesis",
        "prediction": "output persists",
    }

    def trial(d, **kw):
        rec = {
            "status": "responded",
            "finish": "stop",
            "content": json.dumps({"states": [d]}),
        }
        return propose.parse(rec | kw, schema)

    assert trial(state) == ("valid", [state])
    for key, value in [
        ("driver", "future_y"),
        ("target", "u"),
        ("name", " \n"),
        ("effect", "guess"),
        ("equation", "f(y)"),
    ]:
        assert trial(state | {key: value})[1] == []
    assert trial(state, finish="length")[1] == []
    assert trial(state, content='{"states": [], "states":[] }')[1] == []


def test_retain_even_malformed_answers_after_a_time_limit(tmp_path):
    from scripts.latent_hybrid import continue_batch

    source = tmp_path / "first"
    dest = tmp_path / "next"
    plan = {
        "model": "oss",
        "revision": worker.MODELS["oss"][1],
        "worker": sha256(Path(worker.__file__).read_bytes()).hexdigest(),
        "packets": {"a" * 64: packet()},
    }
    propose.stage(source, plan)
    (a, x), (b, y), *_ = worker.requests(plan)
    with (source / "calls.jsonl").open("a") as f:
        worker.append(f, a, worker.identity(plan, x) | {"status": "reserved"})
        worker.append(
            f,
            a,
            worker.identity(plan, x)
            | {"status": "responded", "finish": "length", "content": "{"},
        )
        worker.append(f, b, worker.identity(plan, y) | {"status": "reserved"})
    with pytest.raises(ValueError):
        continue_batch.copy(source, dest, "100", "RUNNING")
    status = continue_batch.copy(source, dest, "100", "TIMEOUT")
    assert status["preserved"] == 1 and status["remaining"] == 9
    assert status["unanswered_reservation"] == [b]
    assert len(worker.receipts(source / "calls.jsonl", plan)) == 2
    assert list(worker.receipts(dest / "calls.jsonl", plan)) == [a]
    with pytest.raises(ValueError):
        continue_batch.copy(source, dest, "100", "TIMEOUT")


@pytest.mark.parametrize("answer,n", [(None, 0), ("unfinished", 1), ("", 1)])
def test_only_empty_server_abort_followed_by_disconnect_is_recoverable(
    tmp_path, answer, n
):
    from scripts.latent_hybrid import continue_batch

    src = tmp_path / "first"
    dst = tmp_path / "second"
    plan = {
        "model": "qwen",
        "revision": worker.MODELS["qwen"][1],
        "worker": sha256(Path(worker.__file__).read_bytes()).hexdigest(),
        "packets": {"b" * 64: packet()},
    }
    propose.stage(src, plan)
    (a, x), (b, y), *_ = worker.requests(plan)
    with (src / "calls.jsonl").open("a") as f:
        for key, body, details in [
            (a, x, {"status": "responded", "finish": "abort", "content": answer}),
            (b, y, {"status": "provider_error", "class": "ConnectionResetError"}),
        ]:
            worker.append(f, key, worker.identity(plan, body) | {"status": "reserved"})
            worker.append(f, key, worker.identity(plan, body) | details)
    before = (src / "calls.jsonl").read_bytes()
    result = continue_batch.copy(src, dst, "42", "TIMEOUT")
    assert result["preserved"] == n
    assert result["remaining"] == 10 - n
    assert len(worker.receipts(dst / "calls.jsonl", plan)) == n
    assert (src / "calls.jsonl").read_bytes() == before
