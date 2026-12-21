"""Exercise the proposal exchange on separate in-memory experiments."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts.curve_families import (
    arity,
    continuation,
    exchange,
    positive,
    prepare,
    run,
    search,
    trial,
)
from scripts.graph_release import locks
from tests.test_prompt_20b_transport import reply
from tests.test_prompt_20b_transport import run as fake_worker


def test_identical_training_arrays_are_excluded_and_groups_receive_equal_weight():
    groups = {"a": "first", "b": "first", "c": "second", "d": "third"}
    costs = {
        "a": {"a": 2, "b": 100, "c": 2, "d": 4},
        "b": {"a": 100, "b": 4, "c": 3, "d": 1},
        "c": {"a": 1, "b": 3, "c": 4, "d": 6},
        "d": {"a": 1, "b": 1, "c": 3, "d": 1},
    }
    result = exchange.comparison(costs, groups)
    assert result["rows"]["a"]["other_panels"] == 3
    assert result["rows"]["c"]["other_panels"] == 4
    assert result["panels"]["own"] == pytest.approx(8 / 3)
    assert result["variants"]["own"] == 2.75
    assert result["variants"]["lower"] == 2
    assert result["variants"]["higher"] == 1
    assert result["panels"]["tied"] == 1
    with pytest.raises(ValueError, match="distinct donor"):
        exchange.comparison(costs, dict.fromkeys(costs, "same"))
    del costs["b"]["c"]
    with pytest.raises(ValueError, match="full finite"):
        exchange.comparison(costs, groups)


def test_slot_replacement_preserves_arity_even_for_symmetric_families():
    assert arity.substitutes([]) == []
    assert arity.substitutes(["X*Y", "exp(X)", "Y+X"]) == [
        "Y*sin(X)",
        "sin(X)",
        "Y*tanh(X)",
    ]
    assert arity.substitutes(["X", "X**2", "sin(X)"]) == list(search.CURVES)
    with pytest.raises(ValueError, match="Too many"):
        arity.substitutes(["X"] * 4)
    with pytest.raises(ValueError, match="Undeclared"):
        arity.substitutes(["unknown(X)"])


def test_probe_distinguishes_negative_scales_identical_arguments_and_zero():
    pytest.importorskip("casadi")
    slots = {"foo": {"text": "coord1"}, "other": {"text": "coord2"}}
    forms = ["-X**2", "X-Y", "X/(1+Y**2)"]
    pool = search.menu(slots, tuple(forms))
    report = arity.compare(slots, forms, [{"expression": key} for key in pool])
    assert report["additional"] == len(pool)
    for term, detail in zip(pool.values(), report["terms"], strict=True):
        if term["family"] == "-X**2":
            assert detail["class"] == "proportional"
            assert detail["wide"]["family"] == "X*Y"
            assert detail["ratio"] == pytest.approx(-(term["scale"] ** 2))
        elif term["family"] == "X-Y" and len(set(term["arguments"])) == 1:
            assert detail["class"] == "near zero"
        else:
            assert detail["class"] == "distinct"
    with pytest.raises(ValueError, match="Unmatched"):
        arity.compare(slots, [], [{"expression": "not from the original search"}])


def test_two_by_two_diagnostic_never_transfers_fitted_models(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    source = tmp_path / "training"
    source.mkdir()
    monkeypatch.setattr(prepare, "identity", lambda: {"fixture": True})
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(exchange, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(arity, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(continuation, "ProcessPoolExecutor", ThreadPoolExecutor)
    pin = locks.pin(source, {}, prepare.identity())
    tasks, requests = {}, {}
    for tag, name in [("e00", "attenuation"), ("e01", "linear")]:
        box = positive.make(name)
        key = content_hash(box)
        folder = source / "parents" / key
        folder.mkdir(parents=True)
        state = sealed_write(
            folder / "case.json", {"value": box | {"status": "eligible"}}
        )
        tasks[name] = {
            "public": key,
            "label": tag,
            "snapshot": state["artifact_sha256"],
            "status": "eligible",
        }
        requests[tag] = prepare.request(box["case"], box["patterns"])
    batch = transport.prepare(source / "20b", requests, keep_order=True)
    sealed_write(
        source / "index.json",
        {"plan": pin, "tasks": tasks, "batch": content_hash(batch)},
    )

    def answer(_, body):
        # Deliberately put the useful formula into the other problem's answer.
        x = "X/(1+Y**2)" if body == batch["requests"]["e01"] else "unknown"
        return reply(body, json.dumps({"first": x, "second": "1", "third": "1"}))

    fake_worker(source / "20b", answer)
    original = run.run(source, "generated")
    folder = tmp_path / "exchange"
    matrix = exchange.exchange(source, folder)
    records = matrix["tasks"]
    for name in records:
        own = records[name]["donors"][name]
        assert own["digest"] == original["cases"][name]["arms"]["proposed"]["digest"]
        assert not (folder / name / name).exists()
    hard = records["e00"]["donors"]
    assert hard["e00"]["solves"] == 0 and hard["e00"]["nmse"] > 0.01
    assert hard["e01"]["nmse"] < 1e-8 and hard["e01"]["masked_replays"] == 10
    assert records["e01"]["donors"]["e00"]["nmse"] < 1e-10
    sub = arity.study(source, tmp_path / "arity")
    assert sub["tasks"]["e00"]["metrics"]["solves"] == 0
    assert sub["tasks"]["e01"]["forms"] == ["Y*sin(X)"]
    assert sub["tasks"]["e01"]["combined"]["counts"]["distinct"] > 0
    run.run(source, "controls")
    continuation.on_models(source, "generated")
    screen = {"tasks": {name: {"action": "ask", "locations": ["y"]} for name in tasks}}
    data = trial.scalar(source, tmp_path, screen)
    assert data["exchange"] == matrix["comparison"]
    assert data["means"]["proposed"] == data["means"]["on_request"]
    assert data["rows"]["e00"]["idea"]["forms"] == []
    assert data["nomination"]["usable_replies"] == 1
    monkeypatch.setattr(
        run, "matched", lambda *_: pytest.fail("fit reused incorrectly")
    )
    assert matrix == exchange.exchange(source, folder)
    assert sub == arity.study(source, tmp_path / "arity")
    (source / "20b/generate-responses/e00.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        exchange.exchange(source, folder)
