"""Check the exact signed-return audit against independent edge transformations."""

from dataclasses import replace
from itertools import pairwise, product

import numpy as np
import pytest
from scipy.linalg import expm

from scripts.feedback_paths.audit import Profile
from scripts.hypothesis_selection.evidence import polarity
from scripts.mechanism_scope import admission, orientation


def test_signed_return_matches_all_changes_in_hidden_coordinates():
    # Two returns can start with z and another with w. One passes through w.
    edges = [("y", "z"), ("z", "y"), ("z", "w"), ("y", "w"), ("w", "y")]
    for signs in product(("-", "+", "variable", None), repeat=len(edges)):
        active = {e: s for e, s in zip(edges, signs, strict=True) if s}
        p = Profile(("z", "w"), set(edges), active, None, [])
        images = {}
        for flags in product((False, True), repeat=2):
            flip = frozenset(
                k for k, value in zip(p.latent, flags, strict=True) if value
            )
            other = {}
            for (a, b), value in active.items():
                if (a in flip) != (b in flip):
                    value = {"+": "-", "-": "+"}.get(value, value)
                other[a, b] = value
            images[flip] = replace(p, active=other)
        for path in (("y", "z", "y"), ("y", "w", "y"), ("y", "z", "w", "y")):
            assert set(pairwise(path)) <= set(edges)
            assert {polarity(a, path) for a in images.values()} == {polarity(p, path)}
        for k in admission.RETURN:
            row = {
                "kind": k,
                "source": "y",
                "target": "y",
                **admission.route(p, k, "y", "y"),
            }
            row["presence"] = row["status"]
            actual = {
                f: admission.route(v, k, "y", "y")["status"] for f, v in images.items()
            }
            for fixed in images:
                res = orientation.possibilities(row, fixed)
                assert {res["original"], res["alternative"]} == {
                    v for f, v in actual.items() if not f & fixed
                }
                assert actual[frozenset(res["flip"])] == res["alternative"]
                assert not fixed.intersection(res["flip"])


def test_malformed_sign_record():
    f = {
        "kind": "inhibitory_return",
        "expected": "-",
        "source": "p",
        "target": "p",
        "routes": [],
        "presence": "consistent",
    }
    with pytest.raises(ValueError, match="summary"):
        orientation.possibilities(f)
    f["routes"] = [
        {"path": ["p", "z", "p"], "signed_part": ["w", "p"], "polarity": "+"}
    ]
    with pytest.raises(ValueError, match="suffix"):
        orientation.possibilities(f)


def test_identical_measured_rollout_despite_changing_last_leg_sign():
    generator = np.array([[-1.0, -2.0], [3.0, -0.3]])
    flip = np.diag([1.0, -1.0])
    initial = np.array([1.0, 0.4])
    relabeled = flip @ generator @ flip
    assert generator[0, 1] * relabeled[0, 1] < 0
    for t in np.linspace(0.0, 3.0, 25):
        first = expm(generator * t) @ initial
        second = expm(relabeled * t) @ (flip @ initial)
        np.testing.assert_allclose(flip @ first, second, atol=1e-13, rtol=1e-13)


def test_unrelated_report_cannot_inherit_sensitivity():
    from scripts.formal_evaluation import identity as ids
    from scripts.mechanism_scope import report

    panel = {"selection": "k", "tasks": {"a": {"selected": "trial"}}}
    study = {
        ids.DIGEST: "pin",
        "systems": [
            {
                "key": "a",
                "table": {
                    "combined/primary": {"key": "trial"},
                    "direct_combined/primary": {"key": "trial"},
                },
            }
        ],
    }
    analysis = {"review": "pin", "results": {"paired": panel, "direct": panel}}
    assert report.attach_orientation(study, analysis)["audit_seal"] == "pin"
    with pytest.raises(ValueError, match="Changed orientation"):
        report.attach_orientation(study, analysis | {"review": "revised"})
    panel["tasks"]["a"]["selected"] = "changed"
    with pytest.raises(ValueError, match="Different equation"):
        report.attach_orientation(study, analysis)
