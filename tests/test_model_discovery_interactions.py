"""Audit every role and the net interaction, even when signs alone look right."""

import itertools
from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.flow_verifier import language, verify
from scripts.model_discovery import interaction, mechanism, witnesses
from tests.test_flow_verifier_actors import flow, realization
from tests.test_model_discovery_mechanism import example


def panel(a, b, serial):
    r = realization(
        flow("u1", "+" + a),
        flow(a if serial else "u1", "+" + b),
        flow(a, "+y1") if not serial else flow(a, "-" + a),
        flow("y1 " + b, "+y1"),
        hidden=("stock", "stock"),
    )
    q = language.Claim("gain_via", "u1", "y1", "internal")
    action = {
        "source": "u1",
        "target": "y1",
        "kind": "positive_relay",
        "status": "consistent",
        "role": "required",
        "basis": "control",
    }
    m = verify.Fit(r, np.zeros(0), None, None, (action,))
    row = verify.apply_role(q, verify.relay(m, q))
    return m, row


@pytest.mark.parametrize("serial", [True, False])
def test_all_participants_and_same_activation(serial):
    for a, b in itertools.permutations(["z1", "z2"]):
        m, row = panel(a, b, serial)
        both = witnesses.collect(m.r, row, m)
        assert sorted(v["actor"] for v in both) == ["z1", "z2"]
        out = mechanism.mechanism(m.r, row, [1.0] * 4, bindings=both)
        assert out["status"] == "conditional_witness"
        assert [v["actor"] for v in out["terms"] if v["qualifies"]] == [b]
        assert witnesses.collect(m.r, row, replace(m, actions=())) == []
        assert not witnesses.collect(m.r, row | {"role": "optional"}, m)
        with pytest.raises(ValueError, match="transmission"):
            witnesses.collect(replace(m.r), row, m)
        m.r.activity.slopes["u1", a][:] = [0, 1]
        m.r.activity.slopes["u1", a if serial else b][:] = [0, 1]
        m.r.activity.points["y1"][:] = [1, 0]
        assert mechanism.mechanism(m.r, row, [1.0] * 4)["status"] == "no_direct_witness"


def test_explicit_stage_and_observed_actor():
    row = example("exclusive_production") | {
        "evidence": {"entries": [{"routes": [{"path": ["z1", "y2", "y1"]}]}]}
    }
    assert mechanism.participants(row | {"actor": "y2"}) == ["y2"]
    r = realization(
        flow("u1 z1", "-z1", "+z2"),
        flow("z2", "-z2", "+y2"),
        flow("y2", "-y2", "+y1"),
        hidden=("stock", "stock"),
        outputs=("y1", "y2"),
    )
    r.activity.slopes["u1", "z1"] *= -1
    q = language.Claim("exclusive_production", "u1", "y1", "y2")
    assert [w["actor"] for w in witnesses.collect(r, row | asdict(q))] == ["y2"]


def test_complementary_response_and_weak_gate_cannot_certify_an_interaction():
    f = graph.Flow(("+y1",), "hill", ("y1", "z1"))
    r = realization(flow("u1", "+z1"), f, replace(f, shape="inhibit"))
    split = mechanism.mechanism(r, example(), [1.0, 0.5, 0.5, 1.0, 1.0])
    assert split["status"] == "no_direct_witness"
    assert (
        len(split["terms"]) == 1 and split["terms"][0]["form"] == "source_without_gate"
    )
    assert split["contrasts"][0]["aligned_knots"] == 0
    assert (
        mechanism.mechanism(r, example(), [1.0, 0.7, 0.5, 1.0, 1.0])["status"]
        == "conditional_witness"
    )
    r = realization(flow("u1", "+z1"), flow("z1", "+y1"), flow("z1 y1", "+y1"))
    out = mechanism.mechanism(r, example(), [1.0, 0.5, 1e-30])
    assert out["status"] == "no_direct_witness" and out["terms"][-1]["written_gate"]
    r = realization(flow("u1", "+z1"), flow("y1 z1 z1", "-y1"), flow("y1 z1", "+y1"))
    out = mechanism.mechanism(r, example(), [1.0, 0.8, 1.0])
    assert out["status"] == "no_direct_witness"
    assert out["contrasts"][0]["opposite_knots"] == 1


@pytest.mark.parametrize("shape", sorted(graph.FUNCTIONS))
def test_product_probes_match_four_corner_and_finite_difference(shape):
    x = np.array([0.0, 0.3, 0.75])
    vals = {"z1": x + 0.1, "y1": x, "u1": x - 0.05}
    for args in (
        ("z1", "y1"),
        ("y1", "z1", "y1"),
        ("z1", "z1", "y1"),
        ("u1", "z1", "y1"),
    ):
        f = graph.Flow(("+y1",), shape, args)

        def rate(a, t, terms=args):
            p = vals | {"z1": a, "y1": t}
            return (
                0.7
                * integrate.shape(shape, p[terms[0]], 0.4, np)
                * np.prod([p[k] for k in terms[1:]], axis=0)
            )

        a = vals["z1"]
        d = 1e-6
        diff, marginal = interaction.effects(f, 0.4, 0.7, vals, "z1", "y1")
        np.testing.assert_allclose(
            diff,
            rate(a, x) - rate(a, x * 0) - rate(a * 0, x) + rate(a * 0, x * 0),
            atol=1e-15,
        )
        expected = (
            a
            * (
                rate(a + d, x)
                - rate(a - d, x)
                - rate(a + d, x * 0)
                + rate(a - d, x * 0)
            )
            / (2 * d)
        )
        np.testing.assert_allclose(marginal, expected, atol=1e-9)
