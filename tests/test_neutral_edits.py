"""One-coordinate edits leave every original forecast intact at zero gain."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import neutral_edits
from scripts.refit_feedback import engine_for
from tests.test_feedback_probes import packet as packet

__all__ = ["packet"]


def _refresh(p):
    """Recompute receipts for a changed toy parent."""
    fit, replay = engine_for(p).replay({"parameters": p["fit"]["parameters"]})
    p.update(fit=fit, curves=replay["curves"])


@pytest.mark.parametrize("receiver", ["y", "z"])
def test_one_signed_gain_preserves_parent_forecasts_masks_and_starts(packet, receiver):
    frozen = deepcopy(packet)
    parent = engine_for(packet)
    edits = neutral_edits.menu(packet, receiver)
    assert [e["id"] for e in edits] == [
        f"curvature:{receiver}:d",
        f"curvature:{receiver}:u",
        f"interaction:{receiver}:d:u",
        f"memory:{receiver}:d",
        f"memory:{receiver}:u",
    ]  # the constant zero forcing v is excluded
    for edit in edits:
        neutral_edits.verify(packet, edit)
        child = engine_for(packet | {"spec": edit["spec"]})
        assert child.keys == [*parent.keys, edit["gain"]]
        assert child.free.tolist() == [*parent.free, True]
        assert child.start[-1] == 0
        for left, right in zip(parent.starts, child.starts, strict=True):
            np.testing.assert_array_equal(left, right[:-1])
        assert edit["parameters"] == packet["fit"]["parameters"] | {edit["gain"]: 0}
        assert (
            child.replay({"parameters": edit["parameters"]})[1]["curves"]
            == packet["curves"]
        )
        for sign in (-1, 1):
            active = edit["parameters"] | {edit["gain"]: 0.05 * sign}
            output = child.replay({"parameters": active})[1]["curves"]
            assert any(
                a["predicted"][receiver] != b["predicted"][receiver]
                for a, b in zip(output, packet["curves"], strict=True)
            )
    assert frozen == packet


def test_algebraic_receiver_can_filter_an_existing_source_causally(packet):
    graph = packet["spec"]["graph"]
    del graph["initializers"]["z"]
    graph["variable_types"]["z"] = "algebraic"
    graph["sources"]["z"] = ["y", "u"]
    packet["spec"]["formula"]["equations"]["z"] = "h*y+k*u"
    _refresh(packet)
    edits = neutral_edits.menu(packet, "z")
    edit = next(e for e in edits if e["id"] == "memory:z:y")
    state = edit["state"]
    graph, formula = edit["spec"]["graph"], edit["spec"]["formula"]
    assert edit["timescale"] == pytest.approx(np.sqrt(3))
    assert graph["initializers"][state] == {
        "mode": "map",
        "public_initials": [],
        "state_initials": [],
    }
    assert formula["initializers"][state] == "0"
    assert set(graph["sources"][state]) == {"y", state}
    child = engine_for(packet | {"spec": edit["spec"]})
    assert (
        child.replay({"parameters": edit["parameters"]})[1]["curves"]
        == packet["curves"]
    )
    point = {"parameters": edit["parameters"] | {edit["gain"]: 0.1}}
    for a, b in zip(child.replay(point)[1]["curves"], packet["curves"], strict=True):
        assert a["predicted"]["y"] == b["predicted"]["y"]
        assert a["predicted"]["z"][0] == b["predicted"]["z"][0]
        assert a["predicted"]["z"][-1] > b["predicted"]["z"][-1]
    # Changing future observations cannot alter an endogenous driver trajectory.
    packet["train"][0]["targets"]["y"][-1] += 50
    _refresh(packet)
    assert edits == neutral_edits.menu(packet, "z")


def test_constant_leading_gains_and_balance_protections(packet):
    packet["contract"]["directions"] = [
        {"id": "a", "target": "y", "driver": "u", "expected_sign": 1}
    ]
    edits = neutral_edits.menu(packet, "y")
    assert [e["id"] for e in edits] == ["curvature:y:d", "memory:y:d", "memory:y:u"]
    packet["contract"]["balance"] = {"conservation": True}
    assert neutral_edits.menu(packet, "y") == []


def test_name_collisions_and_input_order_do_not_break_alignment(packet):
    extra = ["zzProposalGain", "state0_zzProposalMemory"]
    packet["contract"]["auxiliaries"] = extra
    for r in packet["train"]:
        r["auxiliaries"] = {k: [0] * len(r["time"]) for k in extra}
    edits = neutral_edits.menu(packet, "z")
    assert edits[-1]["gain"] > max(extra)
    assert f"state0_{edits[-1]['state']}" not in extra
    packet["train"].reverse()
    assert neutral_edits.menu(packet, "z") == edits


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p["fit"].update(formula_sha256="stale"),
        lambda p: p["fit"]["parameters"].update(c=3),
        lambda p: p["contract"].update(external_inputs=["u"]),
        lambda p: p["train"][0].update(trajectory_id="val_000"),
        lambda p: p["curves"][0]["predicted"]["y"].__setitem__(1, -100),
        lambda p: p["spec"]["formula"]["equations"].update(y="foo(d)"),
    ],
)
def test_reject_unverified_training_inputs(packet, damage):
    damage(packet)
    with pytest.raises(ValueError):
        neutral_edits.menu(packet, "y")


def test_reject_tampered_decomposition_and_unknown_receiver(packet):
    edit = neutral_edits.menu(packet, "y")[-1]
    for key, replacement in [
        ("timescale", 1.0),
        ("parameters", edit["parameters"] | {edit["gain"]: 0.1}),
        ("sources", ["v"]),
        ("receiver", "y); unsafe("),
    ]:
        with pytest.raises(ValueError):
            neutral_edits.verify(packet, edit | {key: replacement})
    edit["spec"]["formula"]["equations"]["z"] += "+1"
    with pytest.raises(ValueError):
        neutral_edits.verify(packet, edit)
