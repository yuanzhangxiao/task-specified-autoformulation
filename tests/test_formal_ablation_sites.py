"""Training anchors, identity and optional LLM evidence."""

from copy import deepcopy

import pytest

from scripts.formal_ablations import design, sites
from scripts.formal_evaluation import identity
from scripts.protected_rehearsal import search, shapes
from tests.test_coupled_revision_rank import _task


def test_screens_are_anonymous_and_use_original_training_anchor():
    study = shapes.Study(**vars(_task()))
    grid = study.grid()
    first = search.origin(study, grid)
    site, _, _ = sites.locate(study, grid, first)
    payload = sites.packet(study, site, [], first)
    assert all(n not in str(payload) for n in ("train_", "distractor", "latent"))
    current = {
        "round": 0,
        "anchor": "p",
        "ask": False,
        "screen": "s",
        "packet": payload,
    }
    index, packets = sites.index(
        {"task": {"sites": [current, current | {"packet": None}]}}
    )
    assert not index["e00"]["ask"]
    assert list(packets) == ["e00"]
    assert "task" not in str(packets["e00"]["messages"])


def test_first_round_screen_does_not_use_later_winners(monkeypatch):
    def option(name, error):
        return {"id": name, "review": {"report": {"nmse": error}}}

    start = option("refit", 1)
    a, b = option("expand0-slot2", 0.9), option("expand1-slot7", 0.2)
    prefix = {"stages": {"refit": start}}
    monkeypatch.setattr(sites.frontier, "recover", lambda *_: [start, a, b])
    assert sites.anchors(None, prefix) == (start, a)
    monkeypatch.setattr(sites.frontier, "recover", lambda *_: [start, b])
    assert sites.anchors(None, prefix) == (start, start)


def test_control_protocol_and_costs_are_unchanged():
    policy = design.controls()
    primary = identity.rules()["primary"]
    expansion = policy["expansion"]
    assert expansion["max_calls"] == primary["max_evaluations_per_revision_slot"]
    assert expansion["audits"] == primary["max_audits_per_revision_slot"]
    assert expansion["attempts_per_site"] * 2 == primary["revision_slots"]["expand"]
    assert "test" not in policy
    tampered = deepcopy(policy)
    tampered["protocol"] = "other"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(design, "read_json", lambda _: tampered)
        with pytest.raises(ValueError, match="Unknown"):
            design.controls()
