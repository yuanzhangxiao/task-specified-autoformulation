"""A shared site, exact ordering and separate costs for an unavailable suggestion."""

from __future__ import annotations

import json

import pytest

from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.coupled_revision import protocol, rank
from scripts.formal_ablations import competition, sites, swap
from scripts.protected_rehearsal import search, shapes
from tests.test_coupled_revision_rank import _task, select, training


def test_terms_share_slots_and_holes_are_retained():
    a, b, c, d = ({"item": n} for n in range(4))
    assert competition.align([c, d], [a, b, c], [a, d, c]) == [None, d, c]
    assert competition.align([d, c, a], [a, b, c], [a, d, c]) == [a, d, c]
    assert competition.align([], [a, b, c]) == [None] * 3
    with pytest.raises(ValueError):
        competition.align([a, b, c, d])
    with pytest.raises(ValueError):
        swap.replace(None, None, None, 3, {}, "bank")


def test_exact_prompt_and_shared_terms():
    study = shapes.Study(**vars(_task()))
    grid = study.grid()
    inc = search.origin(study, grid)
    spot, why, _ = sites.locate(study, grid, inc)
    packet = sites.packet(study, spot, [], inc)
    generation = worker.request("e00", **packet)
    body = json.loads(json.dumps(generation, sort_keys=True))
    row = {
        "packet": content_hash(packet),
        "label": "e00",
        "ordered_request": api._ordered_hash(body),
        "status": "valid",
        "response": "q",
        "physical": "e00",
        "screen": "p",
        "anchor": content_hash(inc),
        "ask": why["ask"],
        "suggestions": ["tanh(T)", "T/(1+T**2)", "__import__('os')"],
    }
    original = protocol.screen(study, grid, inc, expand=True)
    ranking = {"artifact_sha256": "p", "value": original}
    result = competition.menu(study, grid, inc, [], row, ranking)
    # Same keys, different order is a *different* structured decoder request.
    body["response_format"]["json_schema"]["schema"] = packet["schema"]
    with pytest.raises(ValueError):
        competition._verify(
            row | {"ordered_request": api._ordered_hash(body)}, packet, inc, why, "p"
        )
    assert result["bank"][0] == result["20b"][0]
    assert result["20b"].count(None) >= 1
    assert [d["status"] for d in result["diagnostics"]] == [
        "duplicate_operation",
        "shortlisted",
        "invalid_operation",
    ]
    assert result["active"] == 2 and result["novel"] == 1
    for k in ("ordered_request", "packet", "anchor", "screen", "ask"):
        with pytest.raises(ValueError):
            competition._verify(row | {k: None}, packet, inc, why, "p")


def test_no_answer_preserves_only_the_combined_menu():
    spot, _ = select(training())
    pool, summary = rank.pool(spot, [], [])
    result = competition.allocate(pool, summary)
    assert result["bank"] == result["combined"] and any(result["bank"])
    assert result["20b"] == [None] * 3
    slot, accepted = swap._fit(None, [], [], 0, "expand0-slot2", None)
    assert slot["calls"] == 0 and slot["audits"] == accepted == []
