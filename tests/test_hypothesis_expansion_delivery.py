"""The prompt treatment is observable, matched and replayable without outcomes."""

import json

import pytest

from scripts.hypothesis_expansion import competition as trial
from scripts.hypothesis_expansion import delivery, provider
from scripts.latent_hybrid import worker
from scripts.latent_predictions import first, first_worker, signatures


def sample():
    packet = first.packet(
        {
            "background": "Light controls the reading.",
            "driver": "beam",
            "recipient": "dial",
            "recipient_quantity": "level",
            "coefficient_of_h": "positive",
        }
    )
    key = worker.digest(packet)
    spec = {
        "model": "qwen",
        "revision": worker.MODELS["qwen"][1],
        "packets": {key: packet},
    }
    saved = {key: [{"seed": s, "mode": m} for m in trial.MODES for s in [100, 101]]}
    return spec, saved


def test_pair_and_single_requests_are_matched_and_unique():
    spec, saved = sample()
    jobs, blocks = trial.generate(spec, saved)
    all_rows = [pair for p in jobs.values() for pair in provider.batch(worker, p)]
    data = dict(all_rows)
    assert len(all_rows) == len(data) == 44
    ref = dict(first_worker.batch(worker, spec))
    for b in blocks:
        opp = b["calls"]["competing"]
        (two,) = [data[k] for k in b["calls"]["two"]]
        standard = ref[f"{b['role']}-100-{b['mode']}"] | {"seed": b["seed"]}
        if b["prior"]:
            assert not opp
        else:
            assert data[opp[0]] == standard
        assert two | {"messages": standard["messages"]} == standard
        assert two["messages"][1] == standard["messages"][1]
        assert "competing" not in two["messages"][0]["content"]
        assert "different prediction" not in two["messages"][0]["content"]
        one, other = [data[k] for k in b["calls"]["independent"]]
        assert one | {"seed": other["seed"]} == other
        assert one["messages"][1] == standard["messages"][1]
        assert two["max_tokens"] == 2 * one["max_tokens"]
    with pytest.raises(ValueError):
        list(provider.batch(worker, jobs["paired-100"] | {"rows": all_rows * 2}))
    with pytest.raises(ValueError):
        trial.generate(spec, {next(iter(saved)): []})


def test_receipt_replay_and_interrupted_prefix(tmp_path):
    spec, saved = sample()
    job = trial.generate(spec, saved)[0]["paired-100"]
    dest = tmp_path / "jobs" / "a"
    delivery.stage(dest, job)
    assert "provider.py" in (dest / "run.sh").read_text()
    with delivery.use_adapter():
        rows = list(provider.batch(worker, job))
        with (dest / "calls.jsonl").open("a") as f:
            for i, (key, body) in enumerate(rows[:2]):
                base = worker.identity(job, body)
                worker.append(f, key, base | {"status": "reserved"})
                if i == 0:
                    worker.append(
                        f,
                        key,
                        base
                        | {
                            "status": "responded",
                            "finish": "length",
                            "seconds": 1,
                            "usage": {"total_tokens": 13},
                        },
                    )
    with pytest.raises(ValueError):
        delivery.responses(tmp_path, {"a": job})
    new = tmp_path / "jobs" / "b"
    with pytest.raises(ValueError):
        delivery.continuation(job, dest, new, "32", "RUNNING")
    result = delivery.continuation(job, dest, new, "32", "TIMEOUT")
    assert result["preserved"] == 1
    seen = []

    def send(url, body):
        seen.append(body)
        return {
            "model": body["model"],
            "usage": {"total_tokens": 180},
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
        }

    with delivery.use_adapter():
        for _ in range(2):
            worker.run(new, "http://127.0.0.1:8181", send)
    collected = delivery.responses(tmp_path, {"b": job})
    assert len(seen) + 1 == len(rows) == len(collected)
    assert collected[rows[0][0]]["finish"] == "length"
    (new / "plan.json").write_text("{}")
    with pytest.raises(ValueError):
        delivery.responses(tmp_path, {"b": job})


def test_incomplete_single_is_reported_without_changing_other_slot():
    spec, _ = sample()
    packet = next(iter(spec["packets"].values()))
    value = {
        "A": signatures.signature("single") | {"name": "heat", "assumption": "linear"}
    }
    rec = {
        "content": json.dumps(value),
        "status": "responded",
        "seconds": 0.1,
        "finish": "stop",
        "usage": {"total_tokens": 16},
    }
    cache = {"a": rec | {"finish": "length"}, "b": rec}
    row = trial.read_arm(packet, "independent", ["a", "b"], cache)
    assert row["status"] == "truncated" and row["pair"] == {"B": value["A"]}
    assert trial.read_arm(packet, "two", ["b"], cache)["status"] == "invalid"
