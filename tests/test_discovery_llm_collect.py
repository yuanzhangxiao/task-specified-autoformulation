"""No network. Exercise the actual wire contract and all resumption boundaries."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.discovery_llm import collect, questions
from scripts.discovery_llm import protocol as p
from scripts.model_discovery import inputs
from tests.test_feedback_paths_campaign import brief, exchange


def response(body: dict) -> tuple[int, int, dict]:
    sample = exchange("", body | {"seed": 617})
    sample["id"] = "draw-" + str(body["seed"])
    return 200, 0, sample


def job(tmp_path, model="gemma-4-31b-it", rep=1):
    plan = questions.invitation(brief(), p.profile(model, rep))
    path = tmp_path / "plan.json"
    return path, p.save(path, plan), tmp_path / "worker"


def test_preserve_logical_questions_across_repetitions_and_hosts():
    b = brief()
    all_draws = set()
    for model in p.MODELS:
        for rep in range(3):
            plan = questions.invitation(b, p.profile(model, rep))
            for unit in plan["jobs"]:
                body = unit["body"]
                old = inputs.question(b, unit["slot"])
                assert body["model"] == model
                for key in (
                    "messages",
                    "response_format",
                    "n",
                    "temperature",
                    "max_tokens",
                ):
                    assert body[key] == old[key]
                assert body["seed"] == unit["slot"] + 10000 * rep
                assert body["cache"] == {"no-cache": True}
                assert "reasoning_effort" not in body
                if model == "qwen4-35b-a3b":
                    assert body["chat_template_kwargs"] == {"enable_thinking": False}
                else:
                    assert "chat_template_kwargs" not in body
                all_draws.add(p.digest(body))
    assert len(all_draws) == 36
    for model, rep in (("unknown", 1), ("gemma-4-31b-it", True), ("gpt-oss-120b", 3)):
        with pytest.raises(ValueError):
            p.profile(model, rep)


def test_rate_limit_excludes_rejection_and_content_failures_consume_slots(tmp_path):
    args = job(tmp_path)
    calls, waits = [], []

    def send(body):
        calls.append(body["seed"])
        if len(calls) == 1:
            return 429, 7, {}
        _, _, reply = response(body)
        choice = reply["choices"][0]
        choice["message"]["reasoning_content"] = "never-save-this"
        if len(calls) == 3:
            choice["finish_reason"] = "length"
        elif len(calls) == 4:
            choice["message"]["content"] = '{"a":0,"a":1}'
        elif len(calls) == 5:
            choice["message"]["content"] = None
        return 200, 0, reply

    with pytest.raises(ValueError, match="Missing completed"):
        collect.collect(*args)
    out = collect.collect(*args, send=send, sleep=waits.append)
    assert out == collect.collect(*args, send=send) == collect.collect(*args)
    assert 7 <= waits[0] < 8 and len(waits) == 1
    assert calls == [10617, 10617, 10829, 11063, 11237]
    assert all("never-save-this" not in f.read_text() for f in args[2].glob("*.json"))
    plan = p.load(args[0], args[1])
    batch = p.load(args[2] / "responses.json", out[p.SEAL])
    assert len(batch["draws"][0]["attempts"]) == 2
    assert [q["status"] for q in questions.decode(brief(), plan, batch)] == [
        "parsed",
        "unfinished",
        "invalid",
        "bad_size",
    ]
    for k, v in (("request", "forged"), ("slot", 1)):
        corrupt = deepcopy(batch)
        corrupt["draws"][1][k] = v
        with pytest.raises(ValueError):
            questions.decode(brief(), plan, corrupt)
    with pytest.raises(ValueError, match="another plan"):
        questions.decode(
            brief(), questions.invitation(brief(), p.profile("gpt-oss-120b", 1)), batch
        )
    with pytest.raises(ValueError):
        p.load(args[2] / "responses.json", "stale")
    (args[2] / "617-0.end.json").unlink()
    with pytest.raises(RuntimeError, match="Delivery unknown"):
        collect.collect(*args, send=send)
    assert len(calls) == 5


@pytest.mark.parametrize(
    "fault", ["wrong", "off", "duplicate", "network", "invalid", "halt"]
)
def test_fail_closed_with_no_ambiguous_redraw(tmp_path, fault):
    args = job(tmp_path, "qwen4-35b-a3b")
    count = []

    def send(body):
        count.append(1)
        if fault == "halt":
            raise KeyboardInterrupt()
        if fault == "network":
            raise TimeoutError("sensitive server text")
        _, _, item = response(body)
        if fault == "wrong":
            item["model"] = "gpt-oss-120b"
        if fault == "off":
            item["usage"]["completion_tokens_details"] = {"reasoning_tokens": 20}
        if fault == "duplicate":
            item["id"] = "same"
        if fault == "invalid":
            item["choices"] = []
        return 200, 0, item

    with pytest.raises((ValueError, RuntimeError, KeyboardInterrupt)):
        collect.collect(*args, send=send)
    n = len(count)
    with pytest.raises((ValueError, RuntimeError)):
        collect.collect(*args, send=send)
    assert len(count) == n
    assert not (args[2] / "responses.json").exists()
    assert all(
        "sensitive server text" not in f.read_text() for f in args[2].glob("*.json")
    )


def test_untrusted_settings_and_changed_cache(tmp_path):
    path, pin, root = job(tmp_path)
    for key, value in (("model", "other"), ("n", 2), ("max_tokens", 9999)):
        example = p.load(path, pin)
        example["jobs"][0]["body"][key] = value
        bad = tmp_path / (key + ".json")
        with pytest.raises(ValueError, match="generation"):
            collect.collect(
                bad, p.save(bad, example), root, send=lambda _: pytest.fail("issued")
            )
    with pytest.raises(ValueError, match="digest"):
        collect.collect(path, "wrong", root, send=response)
    assert not root.exists()
    collect.collect(path, pin, root, send=response)
    changed = questions.invitation(brief(), p.profile("gpt-oss-120b", 1))
    other = tmp_path / "other.json"
    with pytest.raises(ValueError, match="digest"):
        collect.collect(
            other, p.save(other, changed), root, send=lambda _: pytest.fail("issued")
        )


def test_request_cap(tmp_path):
    args = job(tmp_path)
    count = []

    def busy(body):
        count.append(body)
        return 429, 0, {}

    for _ in range(2):
        with pytest.raises(RuntimeError, match="429"):
            collect.collect(*args, send=busy, sleep=lambda _: None)
    assert len(count) == collect.ATTEMPTS


def test_fixed_origin_wire_and_explicit_backoff(monkeypatch):
    """Use the real serialization and status handling without a network."""
    requests = []
    closed = []
    headers = {}
    packets = {}

    class Gateway:
        status = 200

        def __init__(self, host, timeout):
            assert host == "llm.jetstream-cloud.org" and timeout == 300

        def request(self, method, path, data, headers):
            assert method == "POST"
            assert headers == {"Content-Type": "application/json"}
            self.body = p.decode(data)
            requests.append((path, self.body))

        def getresponse(self):
            return self

        def getheader(self, name, default=None):
            return headers.get(name, default)

        def read(self, size):
            assert size == p.MAX_BYTES + 1 and self.status == 200
            return p.encode(response(self.body)[2])

        def close(self):
            closed.append(True)

    monkeypatch.setattr(collect.http.client, "HTTPSConnection", Gateway)
    for model in p.MODELS:
        body = questions.invitation(brief(), p.profile(model, 0))["jobs"][0]["body"]
        packets[model] = body
        assert collect.post(body) == response(body)
        assert requests[-1] == (f"/{model}/v1/chat/completions", body)
    regular = packets["gpt-oss-120b"]
    headers["X-Litellm-Cache-Key"] = "replay"
    with pytest.raises(ValueError, match="cached"):
        collect.post(regular)
    headers["Retry-After"] = "13"
    Gateway.status = 429
    assert collect.post(regular) == (429, 13, {})
    Gateway.status = 307
    headers["Location"] = "https://elsewhere.invalid"
    assert collect.post(regular)[0] == 307
    assert len(closed) == len(requests) == len(p.MODELS) + 3
