"""Changing coordinates or removing a sufficient witness should not create support."""

from dataclasses import replace

import pytest

from scripts.effect_verifier import checks
from scripts.effect_verifier.language import KINDS, LOCAL, Atom
from tests.test_mechanism_scope_admission import profile


def mod(pr=None, *, source="u1", via="negative", onset=None, alignment="negative"):
    p = pr or profile((source, "z1", "+"), ("z1", "y1", "-"))
    cert = {"invariant": None, "constant_direct": None}
    if onset is not None:
        cert["kernel"] = {
            "initial": onset,
            "global": {
                "positive": "nonnegative",
                "negative": "nonpositive",
                "zero": "zero",
            }[onset],
            "order": 1,
        }
    fields = {
        "via": via,
        "direct": "quiet",
        "free": "mixed",
        "alignment": alignment,
        "contrast": "positive",
    }
    pair = {
        "source": source,
        "target": "y1",
        "certificate": cert,
        "measurements": {
            k: {
                "direction": v,
                "event_counts": {v: 1},
                "min": -1.0,
                "max": 1.0,
                "mesh": 0.0,
                "peak": 1.0,
            }
            for k, v in fields.items()
        },
    }
    return checks.Model(
        p,
        None,
        [],
        set(),
        {},
        {"endpoint": "rate", "pairs": [pair], "max_discrepancy": 0.0},
        {},
    )


def verdict(m, k, mode="effects", role="required"):
    a = Atom("y1" if k in LOCAL else "u1", "y1", k)
    return checks.assess(m, a, role, mode)


def test_offering_all_predicates_and_refusing_unknown_role():
    m = mod()
    for k in KINDS:
        for policy in checks.POLICIES:
            for role in ["required", "forbidden", "optional"]:
                assert verdict(m, k, policy, role)["status"] in checks.TRUTH
    with pytest.raises(ValueError):
        verdict(m, "path", "new_mode")
    with pytest.raises(ValueError):
        verdict(m, "path", role="ignore_this")


def test_relay_cancellation_is_an_unresolved_scientific_effect():
    model = mod(
        profile(("u1", "z1", "+"), ("z1", "y1", "+")), via="quiet", onset="zero"
    )
    assert verdict(model, "positive_relay", "routes")["status"] == "consistent"
    assert verdict(model, "positive_relay")["status"] == "unresolved"
    assert verdict(model, "positive_relay", role="forbidden")["status"] == "unresolved"
    # Competing routes may dominate the named one. Do not require a net sign.
    m = mod(via="mixed")
    assert verdict(m, "negative_relay")["status"] == "consistent"
    assert verdict(m, "negative_relay", "analytic")["status"] == "unresolved"


def test_feedback_sign_and_proof():
    m = mod(source="y1", onset="negative")
    assert verdict(m, "weakening")["basis"] == "analytic"
    mirrored = replace(m, profile=profile(("z1", "y1", "+"), ("y1", "z1", "-")))
    assert verdict(mirrored, "weakening") == verdict(m, "weakening")
    assert verdict(m, "reinforcement")["status"] == "conflict"
    assert verdict(mod(source="y1", via="mixed"), "weakening")["status"] == "unresolved"
    assert (
        verdict(mod(source="y1", via="negative"), "weakening")["basis"]
        == "training_grid"
    )
    assert (
        verdict(mod(source="y1", via="negative"), "weakening", "analytic")["status"]
        == "unresolved"
    )
    unstable = mod(source="y1")
    unstable.effects["max_discrepancy"] = 0.1
    assert verdict(unstable, "weakening")["status"] == "unresolved"


def test_bypass_and_prohibitions_do_not_disappear_with_effects():
    p = profile(("u1", "z1", "+"), ("z1", "y1", "-"), ("u1", "y1", "+"))
    m = mod(p)
    assert verdict(m, "opposition")["status"] == "consistent"
    x = verdict(m, "exclusive_relay")
    assert x["veto"] and x["status"] == "conflict"
    assert verdict(m, "exclusive_relay", role="optional")["veto"] is False
    assert verdict(m, "path", role="forbidden")["status"] == "conflict"
    m = mod(profile(("y1", "z1", "+")))
    assert verdict(m, "upstream", role="forbidden")["basis"] == "absence_by_structure"
    assert verdict(m, "shared_loss", role="forbidden")["status"] == "unresolved"


def test_return_toward_baseline_needs_behavior():
    m = mod()
    assert verdict(m, "adaptation")["status"] == "unresolved"
    bad = replace(m, recovery={("u1", "y1"): {"status": "conflict"}})
    assert verdict(bad, "adaptation")["status"] == "conflict"
    good = replace(m, recovery={("u1", "y1"): {"status": "consistent"}})
    assert verdict(good, "adaptation")["status"] == "consistent"
    assert verdict(good, "adaptation", mode="analytic")["status"] == "unresolved"
    good.effects["endpoint"] = "level"
    assert verdict(good, "increases_rate")["status"] == "unresolved"
    assert verdict(good, "adaptation")["status"] == "consistent"


def test_unique_roles_and_misaligned_signs_fail_closed():
    m = mod(onset="negative", via="positive")
    result = checks.intervention(
        m, Atom("u1", "y1", "negative_relay"), "via", "negative"
    )
    assert result["basis"] == "scope_or_resolution"
    m.effects["pairs"] *= 2
    with pytest.raises(ValueError):
        verdict(m, "negative_relay")
