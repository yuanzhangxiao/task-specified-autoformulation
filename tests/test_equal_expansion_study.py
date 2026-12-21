"""Budget registration, sealed prompts, cached responses and failed draws."""

import json
from collections import Counter

import pytest

from scripts.equal_expansion import panel, study
from tests.test_prompt_20b_transport import reply, run


def provider(_, body):
    data = json.loads(body["messages"][1]["content"])
    assert set(data) == {
        "available_sources",
        "differential_equations",
        "output",
        "training_evidence",
        "public_request",
        "available_families",
        "dependency_clues",
    }
    text = json.dumps(data)
    assert "case-" not in text and "train_" not in text and "seed" not in text
    if body["seed"] == 101:
        return reply(body, "", "length")
    return reply(
        body, json.dumps({"first": "sin(X+Y)", "second": "X**5", "third": "X*Y"})
    )


def test_budget_and_seed_rotation():
    groups = list(study.batches())
    assert len(groups) == 9
    pairs = []
    for _, tags in groups:
        assert len(tags) == 24
        assert Counter(v["seed"] for v in tags.values()) == dict.fromkeys(
            range(100, 112), 2
        )
        pairs.extend((m["case"], m["seed"]) for m in tags.values())
    assert len(set(pairs)) == 216
    assert set(Counter(c for c, _ in pairs).values()) == {3}


def test_pinned_pair_replay_and_missing_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 2)
    frozen = study.freeze(tmp_path)
    assert study.freeze(tmp_path) == frozen
    assert study.read(tmp_path, replies=False)[0] == frozen
    with pytest.raises(ValueError, match="Incomplete"):
        study.read(tmp_path)
    for slug, _ in study.batches():
        run(tmp_path / slug / "20b", provider)
    results = study.read(tmp_path)[1]
    manifest = {
        d["seed"]: d for entry in results.values() for d in entry["draws"].values()
    }
    assert manifest[101]["forms"] == []
    assert manifest[100]["forms"] == ["sin(X+Y)", "X*Y"]
    assert all(len(r["draws"]) == 3 for r in results.values())
    for slug, _ in study.batches():
        run(tmp_path / slug / "20b", lambda *_: pytest.fail("repeated request"))
    assert study.read(tmp_path)[1] == results
    src = tmp_path / "case-000.json"
    src.write_text(src.read_text().replace("train_000", "train_888"))
    with pytest.raises(ValueError, match="digest"):
        study.read(tmp_path)
