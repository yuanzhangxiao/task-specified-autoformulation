"""Sign, feedback and relay checks are independent of scientific naming."""

from dataclasses import asdict

import pytest

from scripts.feedback_paths.graph import Flow, Model, from_sketch, mediation, restore
from tests.test_feedback_paths_campaign import brief


def process(to, source, also="none"):
    return {
        "sign": "+",
        "to": to,
        "shape": "level",
        "a": source,
        "b": "one",
        "c": "one",
        "also": also,
    }


def test_dependency_on_targets_and_latents_but_no_reference_to_measurements():
    a = brief()
    ans = {
        "hidden": [{"initial": "signed"}, {"initial": "stock"}],
        "processes": [
            process("z1", "u1"),
            process("z2", "z1"),
            process("y1", "z2"),
            process("z1", "y1"),
            process("y1", "y1"),
        ],
    }
    m = from_sketch(a, ans)
    assert m.coupled and m == restore(a, asdict(m))
    v = mediation(m.edges, m.z, "u1", "y1")
    assert v["exclusive"] and v["feedback"] == [("y1", "z1", "z2", "y1")]
    assert v["relay"] == [("u1", "z1", "z2", "y1")]
    assert not mediation(m.edges | {("u1", "y1")}, m.z, "u1", "y1")["exclusive"]
    for source in ("future_y1", "trajectory", "z3", "u0"):
        with pytest.raises(ValueError, match="factor"):
            from_sketch(
                a, {**ans, "processes": ans["processes"] + [process("y1", source)]}
            )


def test_feedback_is_not_a_relay_and_removing_a_direct_edge_is_insufficient():
    m = Model(
        ("zero",),
        (
            Flow(("+y1",), "level", ("u1",)),
            Flow(("-y1",), "level", ("z1",)),
            Flow(("+z1",), "level", ("y1",)),
        ),
    )
    m.validate(brief())
    assert not mediation(m.edges, m.z, "u1", "y1")["relay"]
    bypass = {("u1", "y2"), ("y2", "y1"), ("u1", "z1"), ("z1", "y1")}
    v = mediation(bypass, m.z, "u1", "y1")
    assert not v["exclusive"] and v["bypass"] == [("u1", "y2", "y1")]
    with pytest.raises(ValueError, match="contribution"):
        Model(m.hidden, m.flows[1:]).validate(brief())
    with pytest.raises(ValueError, match="Duplicate"):
        Model(m.hidden, (*m.flows, Flow(("-y1",), "level", ("u1",)))).validate(brief())


def test_shared_flow_and_relabeling():
    items = (
        Flow(("+y1", "-z1"), "level", ("z1", "z2")),
        Flow(("+z1",), "level", ("u1",)),
        Flow(("+z2",), "level", ("y1",)),
    )
    n = {"z1": "z2", "z2": "z1"}
    m1 = Model(("stock", "zero"), items)
    m2 = Model(("zero", "stock"), tuple(f.canonical(n) for f in reversed(items)))
    m1.validate(brief())
    m2.validate(brief())
    assert m1.key == m2.key
    with pytest.raises(ValueError, match="process"):
        Flow(("-y1", "+y1"), "level", ("z1",))
    with pytest.raises(ValueError, match="process"):
        Flow(("-y1",), "call", ("z1",))
