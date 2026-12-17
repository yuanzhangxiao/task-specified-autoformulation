"""Exercise roster coverage, clause isolation and complement-only construction."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import integrated_roster as roster
from autoformalism.research import transfer_panel
from scripts import fitting_intake


def _packet(task):
    public = fitting_intake.public
    folder = public.PUBLIC / fitting_intake.TASKS[task]
    train = public.events(folder, "train")
    prompt = (folder / "proposer_prompt.txt").read_text()
    _, contract = fitting_intake.prose_reader.incumbent(prompt, train)
    return contract, train


def test_reservation_preserves_ordinary_prefix_and_original_contract():
    c, train = transfer_panel.train_case("linear")
    saved = deepcopy((c, train))
    batch = roster.generate(c, train, 3)
    assert saved == (c, train)
    first = batch["provenance"][0]
    assert first["origin"] == "isolated_delay" and not first["hypotheses"]
    assert first["paths"][0]["drivers"] == ["drive"]
    assert batch == roster.generate(c, train[::-1], 3)
    ordinary = roster.common_construction.generate(c, train, 2)["shortlist"]
    assert batch["candidates"][1:] == [r["spec"] for r in ordinary]
    one = roster.generate(c, train, 1)
    assert one["candidates"] == batch["candidates"][:1]
    assert [roster.content_hash(s) for s in batch["candidates"]] == [
        r["spec_sha256"] for r in batch["provenance"]
    ]
    json.dumps(batch, allow_nan=False)


def test_nonisolated_or_unrecognized_paths_do_not_spend_a_fit(monkeypatch):
    c, train = transfer_panel.train_case("linear")
    ordinary = roster.common_construction.generate(c, train, 2)["shortlist"]
    monkeypatch.setattr(roster.transfer_recovery, "_private", lambda *_: set())
    batch = roster.generate(c, train, 2)
    assert all(a["reasons"] for a in batch["minimal_attempts"])
    assert batch["candidates"] == [r["spec"] for r in ordinary]
    c["target_domains"]["source"] = "unspecified"
    assert not roster.generate(c, train, 1)["minimal_attempts"]


def test_history_bound_then_driver_hypotheses_without_amending_obligations():
    c, train = _packet("t2-hard")
    before = deepcopy(c)
    batch = roster.generate(c, train, 2)
    assert c == before
    assert len(batch["candidates"]) == 2
    assert batch["minimal_attempts"][0]["reasons"] == [
        "identical histories preclude the mean objective"
    ]
    reserved = batch["provenance"][0]
    assert {h["driver"] for h in reserved["hypotheses"]} == set(c["required_inputs"])
    for h in reserved["hypotheses"]:
        assert h["source"] == h["witness"]["target"] == c["removal"]["driver"]
        assert h["witness"]["error_bound"] > h["witness"]["tolerance"]
    proposal = batch["candidates"][0]
    assert not roster.common_construction.preflight(c, proposal, train)["reasons"]
    assert reserved["paths"][0]["readout"] == c["removal"]["name"]
    assert not roster._hypotheses(
        c | {"initialization_mode": "free"}, train, {c["removal"]["driver"]}
    )


def test_outlet_diversity_inside_fixed_limit():
    c, train = _packet("basin")
    batch = roster.generate(c, train, 6)
    assert len(batch["candidates"]) == 6
    assert len({s["family"].split("-outlet-")[-1] for s in batch["candidates"]}) == 6
    assert all(r["origin"] == "diverse_outlet" for r in batch["provenance"])
    assert batch["candidates"][:2] == roster.generate(c, train, 2)["candidates"]


def test_banned_graph_or_initial_use_and_duplicate_starts(monkeypatch):
    c, train = transfer_panel.train_case("linear")
    c["mode"] = "scalar"  # Only exercise the final shortlist guard.
    c["forbidden_inputs"] = ["drive"]
    graph = {"sources": {"y": ["y"]}, "initializers": {"y": {}}}
    base = {
        "graph": graph,
        "formula": {"parameters": {"k": 1.0}, "equations": {"y": "k*y"}},
    }
    entries = [{"spec": base}]
    for mode in ({"channel": "drive"}, {"public_initials": ["drive"]}):
        touched = graph | {"initializers": {"y": mode}}
        entries.append({"spec": base | {"graph": touched}})
    direct = graph | {"sources": {"y": ["drive", "y"]}}
    entries.append({"spec": base | {"graph": direct}})
    second = deepcopy(base)
    second["formula"]["parameters"]["k"] = 2.0
    entries.append({"spec": second})
    monkeypatch.setattr(
        roster.common_construction, "generate", lambda *_: {"shortlist": entries}
    )
    batch = roster.generate(c, train, 5)
    assert batch["candidates"] == [base]
    assert len(batch["forbidden_exclusions"]) == 3


def test_reject_other_splits_and_invalid_limits_before_proposals(monkeypatch):
    c, train = transfer_panel.train_case("linear")
    monkeypatch.setattr(
        roster.common_construction, "generate", lambda *_: pytest.fail()
    )
    with pytest.raises(ValueError, match="train"):
        roster.generate(c, [train[0] | {"trajectory_id": "val_0"}], 2)
    for budget in [0, True, 1.5]:
        with pytest.raises(ValueError, match="limit"):
            roster.generate(c, train, budget)


def test_endpoint_ban_includes_indirect_effects_and_time_zero_use():
    c, _ = transfer_panel.train_case("linear")
    c["forbidden_paths"] = [{"source": "drive", "target": "receiver"}]
    graph = {
        "sources": {"source": ["drive"], "receiver": ["memory"], "memory": []},
        "initializers": {"memory": {"public_initials": []}},
    }
    assert not roster.forbidden_uses(c, {"graph": graph})
    graph["initializers"]["memory"]["public_initials"].append("drive")
    assert roster.forbidden_uses(c, {"graph": graph}) == ["drive"]
    graph["initializers"].clear()
    graph["sources"]["memory"].append("source")
    assert roster.forbidden_uses(c, {"graph": graph}) == ["drive"]
