"""A sign test can depend on an arbitrary coordinate even if the fit cannot."""

from dataclasses import replace
from itertools import combinations, product
from random import Random

import casadi as ca
import numpy as np
import pytest

from scripts.effect_verifier import axis_audit, orientation
from scripts.feedback_paths.audit import Profile
from scripts.mechanism_scope import admission
from tests.test_mechanism_effects_variations import linear
from tests.test_mechanism_scope_admission import profile


def test_sign_of_the_last_leg_and_whole_loop_are_different_questions():
    p = profile(("y", "z1", "-"), ("z1", "y", "+"))
    q = orientation.reflect(p, {"z1"})
    assert p.loop("y") == q.loop("y")
    a = orientation.range_of_return(p, {"z1"}, "y", "inhibitory_return")
    assert a["sensitive"] and a["original"] == "conflict"
    assert admission.route(q, "inhibitory_return", "y", "y")["status"] == "consistent"
    assert not orientation.range_of_return(p, set(), "y", "inhibitory_return")[
        "sensitive"
    ]
    with pytest.raises(ValueError):
        orientation.range_of_return(p, {"y"}, "y", "inhibitory_return")
    with pytest.raises(ValueError):
        orientation.reflect(p, {"y"})


def test_opposite_tails_from_the_same_hidden_axis_are_linked():
    p = profile(("o", "z1", "+"), ("z1", "o", "-"), ("z1", "f", "+"), ("f", "o", "+"))
    for kind in admission.RETURN:
        assert orientation.range_of_return(p, {"z1"}, "o", kind)["possible"] == [
            "consistent"
        ]


def test_exact_range_matches_exhaustive_reflections():
    rng = Random(2538)
    latent = ("v", "p", "m", "q")
    allnodes = (*latent, "signal", "observed")
    pairs = list(product(allnodes, repeat=2))
    for _ in range(180):
        # Include sign-changing and inactive edges. An irreversible stock stays fixed.
        declared = set(rng.sample(pairs, rng.randint(1, 19)))
        edges = {
            k: rng.choice(["+", "-", "variable"])
            for k in sorted(declared)
            if rng.random() > 0.1
        }
        p = Profile(latent, declared, edges, None, [])
        free = latent[: rng.randrange(5)]
        for kind in admission.RETURN:
            expected = set()
            for n in range(len(free) + 1):
                for subset in combinations(free, n):
                    flipped = orientation.reflect(p, set(subset))
                    r = admission.route(flipped, kind, "observed", "observed")
                    expected.add(r["status"])
                    assert p.loop("observed") == flipped.loop("observed")
            actual = orientation.range_of_return(p, set(free), "observed", kind)
            assert actual["possible"] == sorted(expected)


def test_smooth_nonlinear_hidden_path_is_unchanged_by_reflection():
    model = linear([1, -3], [-1, 2], [2, -1], [[-2, 1], [0, -1]])
    change = ca.vertcat(ca.sin(model.x[2]), 0, model.x[1] ** 2)
    s = replace(model, rhs=model.rhs + change, start=np.array([[0.1], [0.2], [-0.3]]))
    for axes in [{0}, {1}, {0, 1}]:
        row = orientation.check(s, axes, 4)
        assert row["match"] and max(row["errors"].values()) < 1e-13
    with pytest.raises(ValueError):
        orientation.check(s, set(), 2)
    with pytest.raises(ValueError):
        orientation.transform(s, {2})


def test_probe_denominator_excludes_nonbinding_questions_and_readouts():
    finding = {
        "kind": "inhibitory_return",
        "positive": {"status": "consistent"},
        "source": "a",
        "target": "a",
    }
    row = {"cases": {"effects": {"checks": [finding]}}}
    a = {
        "models": {"fit": row, "other": row, "old": row},
        "original": "fit",
        "selection": {"effects": {"qualified": ["fit", "old"], "band": ["fit"]}},
    }
    probe = {"original": "consistent", "sensitive": True}
    entry = {
        "type": "differential",
        "responses": {"a/a/inhibitory_return": probe, "b/b/inhibitory_return": probe},
    }
    results = {"fit": entry, "other": entry, "old": {"type": "inherited"}}
    summary = axis_audit.summarize({"one": a}, {"one": results})
    c = summary["counts"]
    assert c["hypothetical_sensitive"] == 4 and c["binding_sensitive"] == 2
    assert c["unassessed_binding"] == c["in_pool"] == c["selected_sensitive"] == 1
    with pytest.raises(ValueError):
        axis_audit.summarize({"one": a}, {"one": {"fit": entry}})
