"""Exercise a complete blind repeat, including scientific exclusions and links."""

import dataclasses
from copy import deepcopy

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.protected_rehearsal import blind, run, wiring
from tests.test_protected_rehearsal_guardrails import neutral
from tests.test_protected_rehearsal_nominate import example


@pytest.mark.parametrize("prohibition", [False, True])
def test_decisions_survive_name_changes_including_triplets(tmp_path, prohibition):
    s, _, proof, b, _ = example()
    s.expected = np.split(numeric.replay(s.team, b["model"], 8).y, len(s.rows))
    if prohibition:
        proof["contract"]["excluded"] = [["b", "height", "path"]]
    proof["witnesses"] = [
        {
            "target": "height",
            "pair": [r["trajectory_id"] for r in s.rows[:2]],
            "any_of": [["b", "height", "path"]],
        }
    ]
    renamed, other, lookup = blind.anonymize(s, proof)
    assert sorted(lookup, key=lookup.get) == sorted(lookup, reverse=True)
    assert renamed.team.law.targets == [lookup["height"]]
    old, new = tmp_path / "a", tmp_path / "b"
    old.mkdir()
    new.mkdir()
    x = run.select(s, proof, old, "source")
    y = run.select(renamed, other, new, "translated")
    assert x["recovery"]["outcome"] == (
        "no_legal_route" if prohibition else "graph_repaired"
    )
    result = blind.compare(x, y, lookup)
    assert all(
        result[k] for k in ("chosen", "applicable", "grid", "slots", "outcome", "focus")
    )
    broken = deepcopy(y)
    broken["slots"][0]["calls"] += 1
    assert not blind.compare(x, broken, lookup)["slots"]
    assert blind.compare(x, broken, lookup)["different_slots"] == [0]


def test_blinded_controls_retain_center_and_clauses():
    t, _ = neutral()
    p = t.contract.transport_payload

    def alias(x):
        return "column_" + x

    result = blind._transport(p, alias)
    other = dataclasses.replace(
        t, contract=dataclasses.replace(t.contract, transport_payload=result)
    )
    assert wiring.origin(other, "column_w") == wiring.origin(t, "w")
    assert other.structural(other.initial())["eligible"]
