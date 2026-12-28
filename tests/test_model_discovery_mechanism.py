"""A signed path cannot certify a process rate or an unobserved substance."""

from dataclasses import replace

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.model_discovery.mechanism import contributions, mechanism, participants
from tests.test_flow_verifier_actors import flow, realization


def example(kind="gain_via"):
    return {
        "kind": kind,
        "role": "required",
        "status": "consistent",
        "target": "y1",
        "evidence": {
            "witness": {
                "actor": "z1",
                "path": ["u1" if kind == "gain_via" else "y1", "z1", "y1"],
            }
        },
    }


@pytest.mark.parametrize(
    ("effect", "args", "shape", "name", "witness"),
    [
        ("+y1", "z1 y1", "level", "amplification", True),
        ("+y1", "z1", "hill", "source_without_gate", False),
        ("+y1", "z1 y1", "sin", "sign_unknown", False),
        ("-y1", "z1", "level", "loss_without_gate", False),
        ("-y1", "z1 y1", "sat", "removal", True),
        ("+y1", "z1", "inhibit", "suppressed_source", False),
        ("-y1", "y1 z1", "inhibit", "loss_without_gate", False),
    ],
)
def test_gate(effect, args, shape, name, witness):
    kind = (
        "gain_via"
        if name in ("amplification", "source_without_gate", "sign_unknown")
        else "removal_via"
    )
    row = example(kind)
    r = realization(
        flow(row["evidence"]["witness"]["path"][0], "+z1"),
        Flow((effect,), shape, tuple(args.split())),
    )
    got = mechanism(r, row, [1.0, 1.0, 0.5])
    assert got["terms"][0]["form"] == name
    assert (got["status"] == "conditional_witness") == witness
    if witness:
        r.activity.points["z1"][:] = 0
        assert mechanism(r, row, [1.0, 1.0, 0.5])["status"] == "no_direct_witness"


def test_cancellations_and_ambiguity():
    m = Model(("zero",), (flow("z1 y1", "+y1"), flow("y1 z1", "-y1", "+z1")))
    assert not list(contributions(m, [0.7, 0.7], "y1"))
    r = realization(flow("u1", "+z1"), flow("z1 y1", "+y1"))
    r = replace(r, safe=frozenset(["u1"]))
    assert mechanism(r, example(), [1.0, 2.0])["terms"][0]["unoriented"] == ["y1", "z1"]
    for edited in ({"role": "optional"}, {"status": "conflict"}, {"role": "forbidden"}):
        assert not participants(example() | edited)
    e = {"entries": [{"routes": [{"path": ["a", "b", "y1"]}, {"path": ["b", "y1"]}]}]}
    assert participants(example("exclusive_production") | {"evidence": e}) == ["b"]
