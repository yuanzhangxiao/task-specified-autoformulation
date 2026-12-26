"""Fixed input meaning and candidate evidence must stay distinct."""

from dataclasses import replace

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.joint_construction.bounds import Observations
from scripts.joint_construction.requirements import Need, coverage, gaps, read
from tests.test_feedback_paths_campaign import brief

OBS = Observations(frozenset({"u1", "y1"}), (), {}, True)


def test_compose_shared_resource_cut_and_feedback():
    needs = (
        *tuple(
            Need(k, "u1", "y1")
            for k in ("exclusive_relay", "positive_relay", "limited_production")
        ),
        Need("negative_loop", "y1", "y1"),
    )
    out = Flow(("+y1", "-z2"), "level", ("z2",))
    move = Flow(("-z1", "+z2"), "level", ("u1", "z1", "y1"))
    m = Model(("stock", "stock"), (move, out))
    assert not gaps(m, needs, OBS)
    bypass = replace(m, flows=(*m.flows, Flow(("+y1",), "level", ("u1",))))
    assert gaps(bypass, needs, OBS) == (needs[0],)
    split = tuple(replace(move, effects=(a,)) for a in move.effects)
    assert gaps(replace(m, flows=(*split, out)), needs, OBS) == (needs[2],)
    assert gaps(m, needs, replace(OBS, nonnegative=frozenset())) == (needs[2],)
    # The indirect effect through depletion can have the opposite sign.
    assert not gaps(m, (Need("negative_relay", "u1", "y1"),), OBS)
    assert not gaps(m, (Need("adaptation", "u1", "y1"),), OBS)


def test_negative_feedback_need_not_provide_negative_upstream_path():
    m = Model(
        ("signed",),
        (
            Flow(("+z1",), "level", ("y1",)),
            Flow(("-y1",), "level", ("z1",)),
            Flow(("+y1",), "level", ("u1",)),
        ),
    )
    needs = (
        Need("negative_loop", "y1", "y1"),
        Need("negative_relay", "u1", "y1"),
        Need("increases_rate", "u1", "y1"),
    )
    assert gaps(m, needs, OBS) == (needs[1],)
    with pytest.raises(ValueError):
        gaps(m, (Need("invalid", "u1", "y1"),), OBS)


def test_check_coverage_even_if_an_input_description_was_cited():
    b = replace(brief(), text="A. Task\n- Use an internal relay.\nB. Input\n- drive")
    claim = {
        "kind": "hidden_relay",
        "source": "u1",
        "target": "y1",
        "citation": "L4",
        "quote": "- drive",
    }
    record = {"missing": [], "uncovered": {}, "claims": [claim]}
    assert coverage(b, record)["unbound"] == ["L2"]
    claim.update(citation="L2", quote="- Use an internal relay.")
    assert coverage(b, record)["cited_all_bullets"]
    assert read(b, [claim]) == (Need("hidden_relay", "u1", "y1"),)
    with pytest.raises(ValueError):
        read(b, [claim | {"source": "u99"}])
    claim.update(quote="invented")
    with pytest.raises(ValueError):
        coverage(b, record)
