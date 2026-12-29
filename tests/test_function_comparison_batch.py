"""Offline smoke of the portable batch and closed failures."""

from pathlib import Path

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch
from tests.test_discovery_llm_collect import job, response


def arrange(root: Path) -> tuple[str, dict]:
    tags = {}
    for model in p.MODELS:
        path, pin, _ = job(root / model, model)
        tags[model] = batch.put(root, p.load(path, pin))
    return batch.seal(root, "protocol", tags), tags


def test_cache_and_journal_verified(tmp_path, monkeypatch):
    pin, tags = arrange(tmp_path)
    with pytest.raises(RuntimeError):
        batch.run(tmp_path, pin)
    waiting = []
    sent = []

    def draw(body):
        sent.append(body["model"])
        if body["model"] == "gpt-oss-120b" and sent.count(body["model"]) == 1:
            return 429, 8, {}
        return response(body)

    monkeypatch.setattr(collect, "post", draw)
    monkeypatch.setattr(batch.time, "sleep", waiting.append)
    answer = batch.run(tmp_path, pin, True)
    assert len(sent) == 13 and waiting == [45]
    assert batch.run(tmp_path, pin) == batch.run(tmp_path, pin, True) == answer
    assert len(sent) == 13
    cache = tmp_path / "cache" / tags["gpt-oss-120b"]
    (cache / "617-0.end.json").unlink()
    with pytest.raises(RuntimeError):
        batch.run(tmp_path, pin, True)
    assert len(sent) == 13


def test_preflight_refuses_inconsistent_plans(tmp_path, monkeypatch):
    pin, tags = arrange(tmp_path)
    monkeypatch.setattr(collect, "post", lambda _: pytest.fail("network"))
    with pytest.raises(ValueError):
        batch.seal(tmp_path, "protocol", {"a": "1", "b": "1"})
    with pytest.raises(ValueError):
        batch.jobs(tmp_path, "other")
    (tmp_path / "jobs" / (tags["qwen4-35b-a3b"] + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        batch.run(tmp_path, pin, True)
