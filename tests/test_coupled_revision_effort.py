"""Effort comparison independent of model names and coupled system size."""

import pytest

from scripts.coupled_revision import effort, trial
from tests.test_coupled_revision_audit import synthetic_run


def test_fair_split_and_exhaustion():
    for i in range(3 * trial.LIMIT + 1):
        counts = effort.split(i)
        assert (
            sum(counts) == i
            and max(counts) - min(counts) <= 1
            and max(counts) <= trial.LIMIT
        )
    for i in (-1, 0.5, 3 * trial.LIMIT + 1):
        with pytest.raises(ValueError, match="call count"):
            effort.split(i)
    model = {"point": [0.1, 1.2], "terms": []}
    seen = {effort.fingerprint(model, 0, [1, 0])}
    assert effort.next_block(seen, [0, 1], model, 2) == [0]
    assert effort.next_block(seen, [0, 1], model, 3) == [0, 1]
    seen.update(effort.fingerprint(model, 0, [i]) for i in range(2))
    assert effort.next_block(seen, [0, 1], model, 2) == []
    assert len(effort.next_block(set(), list(range(9)), model, 2)) == 7


def test_limited_slots_do_not_repeat_or_transfer_data(tmp_path, monkeypatch):
    source = tmp_path / "source"
    second = tmp_path / "second"
    source.mkdir()
    second.mkdir()
    study, parent, arms, _, _ = synthetic_run(source)

    def apply():
        return effort.control(study, source, "k", second, "new", parent)

    checked = apply()
    assert checked["refit"]["slots"][:2] == arms["A"]["slots"][:2]
    assert checked["expand"]["slots"][:2] == arms["A"]["slots"][:2]
    for u, v in zip(checked["refit"]["used"], checked["expand"]["used"], strict=True):
        assert v <= u
    assert all(x["calls"] <= x["cap"] for x in checked["expand"]["slots"][2:])
    before = (second / "timing.jsonl").read_bytes()
    monkeypatch.setattr(
        effort, "_attempt", lambda *args: pytest.fail("Repeated computation")
    )
    assert apply() == checked
    assert before == (second / "timing.jsonl").read_bytes()


def test_full_effort_with_same_inputs_matches_original(tmp_path):
    study, parent, arms, _, _ = synthetic_run(tmp_path)
    incumbent = trial.source(tmp_path, "common", "k")["winner"]
    screen = trial.source(tmp_path, "round_one", "k")
    log = arms["B"]["slots"][2]
    model, coords = effort.coordinates(
        study.team, incumbent["model"], screen["refit"], 2, log["term"], None
    )
    got = effort._attempt(
        study,
        parent["grid"],
        parent["base"],
        incumbent,
        model,
        coords,
        2,
        trial.LIMIT,
        log["tag"],
    )["slot"]
    for key in ("calls", "status", "integrations", "derivative_replays"):
        assert log[key] == got[key]
    assert log["audits"] == [
        {k: v for k, v in a.items() if k != "z"} for a in got["audits"]
    ]
