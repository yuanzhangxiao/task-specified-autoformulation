"""Fresh public construction and training split isolation for the fitting pilot."""

import json
from pathlib import Path

import pytest

from scripts import fitting_intake as intake


@pytest.mark.parametrize("task", list(intake.TASKS))
def test_only_public_prompt_and_training_enter_dispatch(task, monkeypatch):
    packet = intake.public.PUBLIC / intake.TASKS[task]
    read = Path.read_text
    opened = []

    def checked(path, *args, **kwargs):
        assert path.parent == packet
        opened.append(path.name)
        return read(path, *args, **kwargs)

    # Test all real reader routes without repeating the full search five times.
    expected = [{"family": "second"}, {"family": "first"}]

    def generate(contract, train, limit):
        assert limit == 2
        assert set(contract["targets"]) == train[0]["targets"].keys()
        assert all(row["trajectory_id"].startswith("train_") for row in train)
        return {"shortlist": [{"spec": spec} for spec in expected]}

    monkeypatch.setattr(Path, "read_text", checked)
    monkeypatch.setattr(intake.common_construction, "generate", generate)
    data = intake.prepare(task, 2)
    assert opened == ["proposer_prompt.txt", "train.json"]
    assert data["candidates"] == expected
    assert data["metadata"]["reader"] == ("roles" if task == "t2-hard" else "common")
    assert data["metadata"]["training_sha256"] == intake.content_hash(data["train"])
    assert data["metadata"]["contract_sha256"] == intake.content_hash(data["contract"])


def test_rebuild_matches_and_preserves_prefix():
    one = intake.prepare("basin")
    two = intake.prepare("basin", 2)
    assert one == intake.prepare("basin")
    assert len(two["candidates"]) == 2
    assert one["candidates"] == two["candidates"][:1]
    assert two["metadata"]["candidate_sha256"] == [
        intake.content_hash(s) for s in two["candidates"]
    ]
    json.dumps(two, allow_nan=False)


def test_invalid_request_or_unsuitable_data_never_reach_search(monkeypatch):
    def no_search(*args):
        pytest.fail("Unexpected construction")

    monkeypatch.setattr(intake.common_construction, "generate", no_search)
    with pytest.raises(ValueError, match="Unknown"):
        intake.prepare("../outside")
    for limit in (True, 0, -1, 1.2):
        with pytest.raises(ValueError, match="limit"):
            intake.prepare("basin", limit)
    monkeypatch.setattr(intake.prose_reader, "incumbent", lambda *_: None)
    with pytest.raises(ValueError, match="interpretation"):
        intake.prepare("basin")
    monkeypatch.setattr(intake.public, "read_seal", lambda _: {"name": "val"})
    with pytest.raises(ValueError, match="split"):
        intake.prepare("basin")
