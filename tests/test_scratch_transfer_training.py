"""Run both real fitters with local scripted transport. Exercise adverse cases."""

from pathlib import Path

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch
from scripts.scratch_transfer import registry, training
from tests.test_discovery_llm_collect import response
from tests.test_function_revision_exchange import answer
from tests.test_scratch_transfer_registry import prepare, write_manifest


def test_unmodified_graph_and_function_path(tmp_path, monkeypatch):
    base, root = tmp_path / "panel", tmp_path / "run"
    item = prepare(base, signal=True)
    packet, request = registry.public_paths(base, item)
    monkeypatch.setattr(registry, "original_sources", lambda: {"mock": "test"})
    monkeypatch.setattr(collect, "post", response)
    done = registry.register(base, root, write_manifest(base, item))
    batch.run(root / "transfers/initial", done["initial"], True)
    start = p.load(root / "enroll.json")["plans"]["box/s0"]
    replies = training.transfer(root, "initial", start)
    graph = root / "base"
    output = training.base_fit(packet, request, graph, 0, replies, False)
    assert output == training.base_fit(packet, request, graph, 0, replies, True)
    parent = output[p.SEAL]
    args = packet, request, graph, parent
    left, right = root / "left", root / "right"
    library = training.continuation(*args, left, "library", False)
    pending = training.continuation(*args, right, "auto", False)
    bare = training.check_pair(left, right, library, pending, parent)
    folder = root / "transfers/function"
    plan = p.load(right / "language/1/plan.json", pending["pending"])
    tag = batch.put(folder, plan)
    signed = registry.bundle(folder, parent, {"test": tag})
    shapes = {"first": "T*exp(-T**2)", "second": "bad", "third": "T"}
    monkeypatch.setattr(collect, "post", lambda b: answer(b, shapes))
    batch.run(folder, signed, True)
    reply = training.transfer(root, "function", tag)
    final = training.continuation(*args, right, "auto", False, reply)
    assert bare == training.check_pair(left, right, library, final, parent)
    assert final["source"] == "proposal" and final["effort"]["logical_calls"] == 1
    assert training.continuation(*args, right, "auto", True, reply) == final
    with pytest.raises(ValueError, match="matched control"):
        training.check_pair(left, right, library, final, "0" * 64)
    with pytest.raises(ValueError):
        training.transfer(root, "initial", tag)


def test_clock_must_replay_and_fail_closed(tmp_path: Path):
    first = training.timed(
        tmp_path, "arm", {"input": "v"}, lambda cached: {"a": True}, False
    )
    assert not first["interrupted"]
    assert first == training.timed(
        tmp_path, "arm", {"input": "v"}, lambda cached: {"a": cached}, True
    )
    with pytest.raises(ValueError, match="replay"):
        training.timed(
            tmp_path, "arm", {"input": "v"}, lambda cached: {"a": False}, True
        )
    with pytest.raises(ValueError):
        training.timed(tmp_path, "arm", {"input": "changed"}, lambda _: None, False)
    with pytest.raises(ValueError):
        training.arm_names(3)
    assert training.arm_names(None) == ("algorithm", "algorithm_library")
    with pytest.raises(ValueError):
        training.transfer(tmp_path, "other", "1" * 64)
